import logging
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

from app.llm import REQUIREMENTS_TOOL, TOOL_NAME, AnthropicLLMClient, LLMRequestError
from app.models import JobRequirements

DESCRIPTION = "Senior Python engineer, 5+ years, FastAPI required, Kubernetes a plus. Remote."
TOOL_INPUT = {
    "required_skills": ["Python", "FastAPI"],
    "nice_to_have": ["Kubernetes"],
    "years_experience": 5,
    "seniority": "senior",
    "remote_policy": "remote",
}


def make_message(content: list[Any], stop_reason: str) -> Message:
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model="claude-haiku-5-5",
        content=content,
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=20),
    )


class StubMessages:
    def __init__(self, result: Message | Exception) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Message:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class StubAnthropic:
    def __init__(self, result: Message | Exception) -> None:
        self.messages = StubMessages(result)


def make_client(result: Message | Exception) -> tuple[AnthropicLLMClient, StubAnthropic]:
    stub = StubAnthropic(result)
    return AnthropicLLMClient(api_key="unused", model="claude-haiku-5-5", client=stub), stub


def test_tool_schema_matches_model_fields():
    schema = REQUIREMENTS_TOOL["input_schema"]
    assert set(schema["properties"]) == set(JobRequirements.model_fields)
    assert set(schema["required"]) == set(JobRequirements.model_fields)


def test_extracts_requirements_with_forced_tool():
    tool_use = ToolUseBlock(id="toolu_1", type="tool_use", name=TOOL_NAME, input=TOOL_INPUT)
    llm, stub = make_client(make_message([tool_use], "tool_use"))

    result = llm.extract_job_requirements(DESCRIPTION)

    assert result == JobRequirements(**TOOL_INPUT)
    kwargs = stub.messages.kwargs
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert kwargs["tools"] == [REQUIREMENTS_TOOL]
    assert kwargs["messages"] == [{"role": "user", "content": DESCRIPTION}]


def test_refusal_raises_domain_error():
    text = TextBlock(type="text", text="I can't help with that.", citations=None)
    llm, _ = make_client(make_message([text], "refusal"))
    with pytest.raises(LLMRequestError):
        llm.extract_job_requirements(DESCRIPTION)


def test_invalid_tool_input_raises_domain_error():
    tool_use = ToolUseBlock(
        id="toolu_1", type="tool_use", name=TOOL_NAME, input={"required_skills": "oops"}
    )
    llm, _ = make_client(make_message([tool_use], "tool_use"))
    with pytest.raises(LLMRequestError):
        llm.extract_job_requirements(DESCRIPTION)


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APIConnectionError(
            message="SDK-INTERNAL-DETAIL",
            request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"),
        ),
        anthropic.InternalServerError(
            "SDK-INTERNAL-DETAIL",
            response=httpx2.Response(
                500, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            body=None,
        ),
    ],
)
def test_sdk_errors_become_domain_errors(error, caplog):
    llm, _ = make_client(error)
    logger = logging.getLogger("app")
    logger.addHandler(caplog.handler)
    try:
        with pytest.raises(LLMRequestError) as exc_info:
            llm.extract_job_requirements(DESCRIPTION)
    finally:
        logger.removeHandler(caplog.handler)
    # Neither the SDK message nor the description reaches logs.
    assert caplog.records, "expected a failure log line"
    assert "SDK-INTERNAL-DETAIL" not in caplog.text
    assert DESCRIPTION not in caplog.text
    assert "SDK-INTERNAL-DETAIL" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__
