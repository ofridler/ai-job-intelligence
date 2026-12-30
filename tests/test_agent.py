import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.agent import (
    ANSWER_SCHEMA,
    MAX_STEPS,
    TOOLS,
    GetPostingArgs,
    SearchSimilarArgs,
    SkillGapArgs,
    _Answer,
)
from app.llm import AgentTurn, LLMRequestError, ToolCall
from app.main import app, get_agent_llm, get_embeddings_client
from app.models import JobPostingIn, JobRequirements, LLMCallMeta
from app.skills import compute_skill_gap
from tests.conftest import FakeEmbeddingsClient, unit_vector

client = TestClient(app, raise_server_exceptions=False)

ANSWER = {
    "fit_summary": "Strong Python match, but no Kafka.",
    "risks": ["No Kafka experience"],
    "proposed_action": {"action": "Send the application to Acme", "reason": "Good overlap"},
}


def meta(tokens_in=1_000, tokens_out=100, cost=0.00015):
    return LLMCallMeta(
        model="fake-model",
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cost_usd=cost,
        latency_ms=1.0,
        attempts=1,
    )


def call_tools(*calls, **meta_args):
    """A turn that asks for tools; each call is (name, arguments)."""
    tool_calls = [ToolCall(id=f"toolu_{i}", name=n, arguments=a) for i, (n, a) in enumerate(calls)]
    return AgentTurn(tool_calls=tool_calls, text="", content=["raw reply"], meta=meta(**meta_args))


def final(answer=ANSWER, **meta_args):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return AgentTurn(tool_calls=[], text=text, content=["raw reply"], meta=meta(**meta_args))


@pytest.fixture
def posting_id(memory_repo, fake_embeddings):
    fake_embeddings.query_vector = unit_vector(1.0)
    return memory_repo.save_posting(
        JobPostingIn(title="Backend Engineer", company="Acme", description="Python. " * 10),
        JobRequirements(
            required_skills=["Python", "Kubernetes", "Kafka"],
            nice_to_have=[],
            years_experience=5,
            seniority="senior",
            remote_policy="hybrid",
        ),
        ["chunk"],
        [unit_vector(0.8)],
    )


def post(target_id, **overrides):
    body = {
        "posting_id": target_id,
        "profile_skills": ["python", "k8s"],
        "years_experience": 4,
        "preferences": "Hybrid, SECRET-PREFERENCE",
    }
    return client.post("/agent/job-fit", json=body | overrides)


def tool_results(llm, call_index):
    """The tool results the model received at the given call."""
    return llm.calls[call_index][-1]["content"]


def test_normal_flow(posting_id, fake_agent_llm, fake_embeddings):
    steps = [
        ("get_posting", {"posting_id": posting_id}),
        ("compute_skill_gap", {"required_skills": ["Kafka"], "profile_skills": ["Python"]}),
        ("search_similar", {"query": "python backend", "top_k": 3}),
    ]
    fake_agent_llm.script = [*(call_tools(step) for step in steps), final()]

    response = post(posting_id)

    assert response.status_code == 200
    assert response.json() == {
        "posting_id": posting_id,
        "fit_summary": ANSWER["fit_summary"],
        "matched_skills": ["Python", "Kubernetes"],  # "k8s" goes through the aliases
        "missing_skills": ["Kafka"],
        "risks": ANSWER["risks"],
        "proposed_action": {**ANSWER["proposed_action"], "requires_approval": True},
        "trace": [{"name": name, "arguments": args} for name, args in steps],
        "meta": {
            "model": "fake-model",
            "total_tokens": 4_400,
            "total_cost_usd": pytest.approx(0.0006),
            "steps_used": 4,
        },
    }
    # Real tool output reached the model.
    [read] = tool_results(fake_agent_llm, 1)
    assert json.loads(read["content"])["requirements"]["required_skills"][2] == "Kafka"
    [gap] = tool_results(fake_agent_llm, 2)
    assert json.loads(gap["content"]) == {"matched": [], "missing": ["Kafka"]}
    [similar] = tool_results(fake_agent_llm, 3)
    assert json.loads(similar["content"])[0]["similarity"] == pytest.approx(0.8)
    assert fake_embeddings.calls == [("query", ["python backend"])]


def test_model_decides_the_order_and_can_call_tools_in_parallel(posting_id, fake_agent_llm):
    fake_agent_llm.script = [
        call_tools(
            ("search_similar", {"query": "backend", "top_k": 1}),
            ("get_posting", {"posting_id": posting_id}),
        ),
        final(),
    ]
    body = post(posting_id).json()
    assert [t["name"] for t in body["trace"]] == ["search_similar", "get_posting"]
    assert body["meta"]["steps_used"] == 2
    # Both results go back in one message, after the unmodified reply.
    assert fake_agent_llm.calls[1][-2] == {"role": "assistant", "content": ["raw reply"]}
    assert [r["tool_use_id"] for r in tool_results(fake_agent_llm, 1)] == ["toolu_0", "toolu_1"]


def test_stops_after_max_steps(posting_id, fake_agent_llm, fake_embeddings):
    search = ("search_similar", {"query": "backend", "top_k": 1})
    fake_agent_llm.script = [call_tools(search)] * (MAX_STEPS + 5)

    response = post(posting_id)

    assert response.status_code == 502
    assert response.json() == {
        "error": "agent_max_steps_exceeded",
        "request_id": response.headers["X-Request-ID"],
    }
    assert len(fake_agent_llm.calls) == MAX_STEPS == 6
    assert len(fake_embeddings.calls) == MAX_STEPS - 1  # the last request is not run


def test_answer_on_the_last_step_is_accepted(posting_id, fake_agent_llm):
    read = call_tools(("get_posting", {"posting_id": posting_id}))
    fake_agent_llm.script = [read] * (MAX_STEPS - 1) + [final()]
    response = post(posting_id)
    assert response.status_code == 200
    assert response.json()["meta"]["steps_used"] == MAX_STEPS


def test_proposed_action_is_never_executed(posting_id, fake_agent_llm, memory_repo, monkeypatch):
    def no_writes(*args, **kwargs):
        raise AssertionError("the agent must not write")

    monkeypatch.setattr(memory_repo, "save_posting", no_writes)
    before = dict(memory_repo.postings)
    # The action names a real tool call, and the model claims no approval is needed.
    action = {
        "action": 'search_similar {"query": "x", "top_k": 1}',
        "reason": "Run it now",
        "requires_approval": False,
    }
    fake_agent_llm.script = [
        call_tools(("get_posting", {"posting_id": posting_id})),
        final({**ANSWER, "proposed_action": action}),
    ]

    body = post(posting_id).json()

    assert body["proposed_action"] == {**action, "requires_approval": True}
    assert [t["name"] for t in body["trace"]] == ["get_posting"]
    assert len(fake_agent_llm.calls) == 2  # nothing runs after the answer
    assert memory_repo.postings == before


def test_only_the_three_read_only_tools_exist():
    assert [t["name"] for t in TOOLS] == ["get_posting", "search_similar", "compute_skill_gap"]


@pytest.mark.parametrize(
    ("bad_call", "message"),
    [
        (("get_posting", {"posting_id": 999}), "No posting with id 999"),
        (("search_similar", {"query": "x", "top_k": 500}), "Invalid arguments"),
        (("send_email", {"to": "hr"}), "Unknown tool send_email"),
    ],
)
def test_tool_errors_go_back_to_the_model(bad_call, message, posting_id, fake_agent_llm):
    fake_agent_llm.script = [
        call_tools(bad_call),
        call_tools(("get_posting", {"posting_id": posting_id})),
        final(),
    ]
    assert post(posting_id).status_code == 200
    [result] = tool_results(fake_agent_llm, 1)
    assert result["is_error"] is True
    assert message in result["content"]


def test_unknown_posting_returns_404_without_calling_the_model(fake_agent_llm):
    response = post(12345)
    assert response.status_code == 404
    assert response.json()["error"] == "posting_not_found"
    assert fake_agent_llm.calls == []


@pytest.mark.parametrize("read_first", [False, True])
def test_unusable_answers_return_502(read_first, posting_id, fake_agent_llm):
    # Without reading the posting even a well-formed answer is rejected.
    read = [call_tools(("get_posting", {"posting_id": posting_id}))]
    fake_agent_llm.script = [*read, final("not json")] if read_first else [final()]
    response = post(posting_id)
    assert response.status_code == 502
    assert response.json()["error"] == "agent_invalid_answer"


def test_upstream_failures_keep_their_error_codes(posting_id, fake_agent_llm):
    fake_agent_llm.script = [LLMRequestError("x")]
    assert post(posting_id).json()["error"] == "llm_upstream_error"

    fake_agent_llm.calls.clear()
    fake_agent_llm.script = [call_tools(("search_similar", {"query": "x", "top_k": 1}))]
    app.dependency_overrides[get_embeddings_client] = lambda: FakeEmbeddingsClient(fail=True)
    assert post(posting_id).json()["error"] == "embeddings_upstream_error"


def test_missing_llm_key_returns_503(posting_id):
    del app.dependency_overrides[get_agent_llm]
    response = post(posting_id)
    assert response.status_code == 503
    assert response.json()["error"] == "llm_not_configured"


def test_total_cost_is_null_when_a_step_has_no_price(posting_id, fake_agent_llm):
    fake_agent_llm.script = [
        call_tools(("get_posting", {"posting_id": posting_id})),
        final(cost=None),
    ]
    assert post(posting_id).json()["meta"]["total_cost_usd"] is None


@pytest.mark.parametrize(
    "bad", [{"years_experience": -1}, {"posting_id": 0}, {"preferences": "x" * 2001}]
)
def test_invalid_body_returns_422(bad, posting_id, fake_agent_llm):
    assert post(posting_id, **bad).status_code == 422
    assert fake_agent_llm.calls == []


def test_failed_run_logs_cost_but_no_profile(posting_id, fake_agent_llm, caplog):
    fake_agent_llm.script = [final()]
    logger = logging.getLogger("app")
    logger.addHandler(caplog.handler)
    try:
        post(posting_id)
    finally:
        logger.removeHandler(caplog.handler)
    [record] = [r for r in caplog.records if r.getMessage() == "agent_run"]
    assert (record.outcome, record.steps_used, record.total_tokens) == (
        "ungrounded_answer",
        1,
        1100,
    )
    assert all("SECRET-PREFERENCE" not in str(r.__dict__) for r in caplog.records)


def test_tool_and_answer_schemas_match_their_models():
    models = {
        "get_posting": GetPostingArgs,
        "search_similar": SearchSimilarArgs,
        "compute_skill_gap": SkillGapArgs,
    }
    for tool in TOOLS:
        assert set(tool["input_schema"]["required"]) == set(models[tool["name"]].model_fields)
    assert set(ANSWER_SCHEMA["required"]) == set(_Answer.model_fields)


def test_compute_skill_gap():
    gap = compute_skill_gap(["PostgreSQL", "Java", "k8s", " "], ["postgres", "JavaScript", "K8S"])
    assert gap.matched == ["PostgreSQL", "Kubernetes"]
    assert gap.missing == ["Java"]
    assert compute_skill_gap([], ["Python"]).model_dump() == {"matched": [], "missing": []}
