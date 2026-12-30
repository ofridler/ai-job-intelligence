import logging
import random

import anthropic
import pytest
from anthropic.types import TextBlock, ToolUseBlock

from app.llm import (
    CALL_TOOL_INSTRUCTION,
    MAX_ATTEMPTS,
    REQUIREMENTS_TOOL,
    TOOL_NAME,
    AnthropicLLMClient,
    LLMRequestError,
    cost_usd,
)
from app.models import JobRequirements
from tests.sdk_stubs import (
    TOOL_INPUT,
    FakeClock,
    connection_error,
    make_client,
    make_message,
    status_error,
    timeout_error,
)

DESCRIPTION = "Senior Python engineer, 5+ years, FastAPI required, Kubernetes a plus. Remote."


@pytest.fixture
def app_logs(caplog):
    logger = logging.getLogger("app")
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


def records(caplog, message):
    return [r for r in caplog.records if r.getMessage() == message]


# --- request shape and parsing ---


def test_tool_schema_matches_model_fields():
    schema = REQUIREMENTS_TOOL["input_schema"]
    assert set(schema["properties"]) == set(JobRequirements.model_fields)
    assert set(schema["required"]) == set(JobRequirements.model_fields)


def test_success_returns_requirements_and_meta():
    llm, stub, _ = make_client([make_message(input_tokens=1_000, output_tokens=200)])

    result = llm.extract_job_requirements(DESCRIPTION)

    assert result.requirements == JobRequirements(**TOOL_INPUT)
    assert result.meta.model == "claude-haiku-5-5"
    assert (result.meta.input_tokens, result.meta.output_tokens) == (1_000, 200)
    assert result.meta.cost_usd == pytest.approx(0.0002)  # 1000*0.10/1M + 200*0.50/1M
    assert result.meta.attempts == 1
    kwargs = stub.messages.calls[0]
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert kwargs["tools"] == [REQUIREMENTS_TOOL]
    assert kwargs["messages"] == [{"role": "user", "content": DESCRIPTION}]
    assert kwargs["timeout"] == 30.0


def test_sdk_client_has_builtin_retries_disabled():
    llm = AnthropicLLMClient(api_key="sk-test", model="claude-haiku-5-5")
    assert llm._client.max_retries == 0


def test_refusal_is_not_retried():
    text = TextBlock(type="text", text="I can't help with that.", citations=None)
    llm, stub, clock = make_client([make_message([text], stop_reason="refusal")])
    with pytest.raises(LLMRequestError):
        llm.extract_job_requirements(DESCRIPTION)
    assert len(stub.messages.calls) == 1
    assert clock.sleeps == []


def test_invalid_tool_output_is_not_retried():
    bad = ToolUseBlock(id="t", type="tool_use", name=TOOL_NAME, input={"required_skills": "x"})
    llm, stub, _ = make_client([make_message([bad])])
    with pytest.raises(LLMRequestError):
        llm.extract_job_requirements(DESCRIPTION)
    assert len(stub.messages.calls) == 1


# --- retry policy ---


@pytest.mark.parametrize(
    "transient",
    [status_error(429), status_error(500), status_error(529), timeout_error(), connection_error()],
)
def test_transient_failure_then_success(transient):
    llm, stub, clock = make_client([transient, make_message()])

    result = llm.extract_job_requirements(DESCRIPTION)

    assert result.meta.attempts == 2
    assert len(stub.messages.calls) == 2
    assert len(clock.sleeps) == 1
    assert 0 <= clock.sleeps[0] <= 1.0  # full jitter, first backoff capped at base
    assert result.meta.latency_ms == pytest.approx(clock.sleeps[0] * 1000, abs=0.01)


@pytest.mark.parametrize("status", [400, 401, 403])
def test_permanent_failure_is_not_retried(status, app_logs):
    llm, stub, clock = make_client([status_error(status), make_message()])

    with pytest.raises(LLMRequestError):
        llm.extract_job_requirements(DESCRIPTION)

    assert len(stub.messages.calls) == 1
    assert clock.sleeps == []
    [failed] = records(app_logs, "llm_call_failed")
    assert failed.attempts == 1
    assert failed.last_status == status


def test_retries_exhausted_after_max_attempts(app_logs):
    llm, stub, clock = make_client([timeout_error()] * MAX_ATTEMPTS)

    with pytest.raises(LLMRequestError) as exc_info:
        llm.extract_job_requirements(DESCRIPTION)

    assert len(stub.messages.calls) == MAX_ATTEMPTS == 3
    assert len(clock.sleeps) == MAX_ATTEMPTS - 1
    assert 0 <= clock.sleeps[1] <= 2.0  # second backoff: up to base * 2
    [failed] = records(app_logs, "llm_call_failed")
    assert failed.attempts == 3
    assert failed.last_error_type == "APITimeoutError"
    assert len(records(app_logs, "llm_retry")) == 2
    # Nothing sensitive leaks into the error or the logs.
    assert exc_info.value.__cause__ is None and exc_info.value.__suppress_context__
    assert DESCRIPTION not in app_logs.text
    for record in app_logs.records:
        assert DESCRIPTION not in str(record.__dict__)
        assert "SDK-INTERNAL-DETAIL" not in str(record.__dict__)


def test_retry_after_header_is_honoured():
    llm, _, clock = make_client([status_error(429, {"retry-after": "7"}), make_message()])
    result = llm.extract_job_requirements(DESCRIPTION)
    assert clock.sleeps == [7.0]
    assert result.meta.attempts == 2


def test_time_budget_stops_retries():
    # The first attempt uses 59s of the 60s budget; a 2s retry-after would overrun it.
    clock = FakeClock()
    llm, stub, _ = make_client(
        [status_error(429, {"retry-after": "2"}), make_message()], clock=clock
    )
    original_create = stub.messages.create

    def slow_create(**kwargs):
        clock.now += 59
        return original_create(**kwargs)

    stub.messages.create = slow_create

    with pytest.raises(LLMRequestError):
        llm.extract_job_requirements(DESCRIPTION)
    assert clock.sleeps == []
    assert len(stub.messages.calls) == 1


def test_per_attempt_timeout_shrinks_with_remaining_budget():
    clock = FakeClock()
    llm, stub, _ = make_client(
        [status_error(503, {"retry-after": "45"}), make_message()], clock=clock
    )
    llm.extract_job_requirements(DESCRIPTION)
    assert stub.messages.calls[0]["timeout"] == 30.0
    assert stub.messages.calls[1]["timeout"] == pytest.approx(15.0)  # 60 - 45


def test_backoff_uses_injected_rng():
    llm, _, clock = make_client([status_error(500), make_message()])
    llm._rng = random.Random(42)
    expected = random.Random(42).uniform(0, 1.0)
    llm.extract_job_requirements(DESCRIPTION)
    assert clock.sleeps == [expected]


# --- cost ---


def test_cost_calculation():
    # 100K input at $0.10 + 1M output at $0.50 (still the standard tier).
    assert cost_usd("claude-haiku-5-5", 100_000, 1_000_000) == pytest.approx(0.51)
    assert cost_usd("claude-sonnet-5-6", 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert cost_usd("claude-sonnet-5-6", 2_000, 500) == pytest.approx(0.009)
    # Haiku 5.5 prompts above 100K input tokens bill at $0.50 / $2.50.
    assert cost_usd("claude-haiku-5-5", 100_000, 0) == pytest.approx(0.01)
    # 100_001*0.50/1M + 1_000*2.50/1M = 0.0525005, rounded to 6 places.
    assert cost_usd("claude-haiku-5-5", 100_001, 1_000) == 0.0525
    assert cost_usd("unknown-model", 1_000, 1_000) is None


def test_unpriced_model_still_succeeds_with_null_cost():
    llm, _, _ = make_client([make_message()], model="some-future-model")
    result = llm.extract_job_requirements(DESCRIPTION)
    assert result.meta.cost_usd is None


def test_success_log_line_has_cost_and_attempts(app_logs):
    llm, _, _ = make_client([make_message()])
    llm.extract_job_requirements(DESCRIPTION)
    [line] = records(app_logs, "llm_call")
    assert line.cost_usd == pytest.approx(0.0002)
    assert line.attempts == 1
    assert DESCRIPTION not in str(line.__dict__)


# --- per-model request config ---


def test_haiku_request_forces_tool_without_effort():
    llm, stub, _ = make_client([make_message()], model="claude-haiku-5-5")
    llm.extract_job_requirements(DESCRIPTION)
    kwargs = stub.messages.calls[0]
    assert kwargs["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert kwargs["max_tokens"] == 2048
    assert kwargs["output_config"] is anthropic.omit
    assert CALL_TOOL_INSTRUCTION not in kwargs["system"]


@pytest.mark.parametrize("model", ["claude-sonnet-5-6", "some-future-model"])
def test_non_forcing_models_use_auto_tool_choice(model):
    llm, stub, _ = make_client([make_message()], model=model)
    result = llm.extract_job_requirements(DESCRIPTION)
    kwargs = stub.messages.calls[0]
    assert kwargs["tool_choice"] == {"type": "auto"}
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["max_tokens"] == 8000
    assert kwargs["system"].endswith(CALL_TOOL_INSTRUCTION)
    assert kwargs["tools"] == [REQUIREMENTS_TOOL]
    assert result.requirements == JobRequirements(**TOOL_INPUT)


def test_text_reply_without_tool_call_is_an_error():
    text = TextBlock(type="text", text='{"required_skills": []}', citations=None)
    llm, stub, _ = make_client(
        [make_message([text], stop_reason="end_turn")], model="claude-sonnet-5-6"
    )
    with pytest.raises(LLMRequestError):
        llm.extract_job_requirements(DESCRIPTION)
    assert len(stub.messages.calls) == 1


def test_system_prompt_carries_skill_rules():
    llm, stub, _ = make_client([make_message()])
    llm.extract_job_requirements(DESCRIPTION)
    system = stub.messages.calls[0]["system"]
    assert "One skill per item" in system
    assert "'Go or Python' becomes 'Go' and 'Python'" in system
    assert "in English" in system
    assert "generic filler" in system


# --- agent turns ---

AGENT_TOOL = {"name": "get_posting", "input_schema": {"type": "object", "properties": {}}}
AGENT_CALL = ToolUseBlock(
    id="toolu_9", type="tool_use", name="get_posting", input={"posting_id": 3}
)
AGENT_TEXT = TextBlock(type="text", text='{"ok": true}', citations=None)


def next_turn(llm):
    messages = [{"role": "user", "content": "SECRET-PROFILE"}]
    return llm.next_turn("system", messages, [AGENT_TOOL], {"type": "object"})


def test_agent_turn_returns_tool_calls_and_lets_the_model_choose():
    message = make_message([AGENT_CALL])
    llm, stub, _ = make_client([message])

    turn = next_turn(llm)

    [call] = turn.tool_calls
    assert (call.id, call.name, call.arguments) == ("toolu_9", "get_posting", {"posting_id": 3})
    assert turn.content == message.content
    assert turn.meta.cost_usd == pytest.approx(0.0002)
    kwargs = stub.messages.calls[0]
    assert kwargs["tool_choice"] == {"type": "auto"}  # not forced, even on Haiku
    assert kwargs["tools"] == [AGENT_TOOL]
    assert kwargs["output_config"]["format"] == {
        "type": "json_schema",
        "schema": {"type": "object"},
    }


def test_agent_turn_returns_final_answer():
    llm, _, _ = make_client([make_message([AGENT_TEXT], stop_reason="end_turn")])
    turn = next_turn(llm)
    assert turn.tool_calls == []
    assert turn.text == '{"ok": true}'


def test_agent_turn_uses_the_shared_retry_policy(app_logs):
    llm, _, clock = make_client([status_error(529), make_message([AGENT_CALL])])
    assert next_turn(llm).meta.attempts == 2
    assert len(clock.sleeps) == 1
    assert all("SECRET-PROFILE" not in str(r.__dict__) for r in app_logs.records)


@pytest.mark.parametrize(
    ("content", "stop_reason"),
    [
        ([AGENT_CALL], "max_tokens"),  # the call may be cut off
        ([AGENT_TEXT], "refusal"),
        ([AGENT_TEXT], "schema_enforcement_failed"),
        ([], "end_turn"),
    ],
)
def test_agent_turn_rejects_unusable_responses(content, stop_reason):
    llm, stub, _ = make_client([make_message(content, stop_reason=stop_reason)])
    with pytest.raises(LLMRequestError):
        next_turn(llm)
    assert len(stub.messages.calls) == 1
