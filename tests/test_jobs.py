from fastapi.testclient import TestClient

from app.llm import LLMExtraction
from app.main import app, get_llm_client
from tests.conftest import FAKE_META, FAKE_REQUIREMENTS, FakeLLMClient
from tests.sdk_stubs import make_client, make_message, status_error

client = TestClient(app)

# 14 words, 72 characters.
DESCRIPTION = "We are hiring a backend engineer to build Python APIs for our data team."

VALID_POSTING = {
    "title": "Backend Engineer",
    "company": "Acme",
    "location": "Remote",
    "description": DESCRIPTION,
}


def test_analyze_valid_posting(fake_llm):
    response = client.post("/jobs/analyze", json=VALID_POSTING)
    assert response.status_code == 200
    assert response.json() == {
        "title": "Backend Engineer",
        "company": "Acme",
        "location": "Remote",
        "description_word_count": 14,
        "status": "received",
        "requirements": {
            "required_skills": ["Python", "FastAPI"],
            "nice_to_have": ["Docker"],
            "years_experience": 3,
            "seniority": "mid",
            "remote_policy": "remote",
        },
        "meta": {
            "model": "fake-model",
            "input_tokens": 100,
            "output_tokens": 50,
            "cost_usd": 0.000035,
            "latency_ms": 12.5,
            "attempts": 1,
        },
    }
    assert fake_llm.calls == [DESCRIPTION]


def test_analyze_missing_title_returns_422():
    payload = {k: v for k, v in VALID_POSTING.items() if k != "title"}
    response = client.post("/jobs/analyze", json=payload)
    assert response.status_code == 422


def test_analyze_short_description_returns_422():
    payload = {**VALID_POSTING, "description": "x" * 49}
    response = client.post("/jobs/analyze", json=payload)
    assert response.status_code == 422


def test_analyze_without_api_key_returns_503():
    # Run the real dependency; the conftest settings have no key.
    del app.dependency_overrides[get_llm_client]
    response = client.post("/jobs/analyze", json=VALID_POSTING)
    assert response.status_code == 503
    assert response.json() == {
        "error": "llm_not_configured",
        "request_id": response.headers["X-Request-ID"],
    }


def test_analyze_llm_failure_returns_502():
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient(fail=True)
    response = client.post("/jobs/analyze", json=VALID_POSTING)
    assert response.status_code == 502
    assert response.json() == {
        "error": "llm_upstream_error",
        "request_id": response.headers["X-Request-ID"],
    }
    assert "fake failure" not in response.text


def test_analyze_permanent_llm_error_returns_502_without_retry():
    # Real AnthropicLLMClient, stubbed SDK: a 400 must not be retried.
    llm, stub, clock = make_client([status_error(400)])
    app.dependency_overrides[get_llm_client] = lambda: llm
    response = client.post("/jobs/analyze", json=VALID_POSTING)
    assert response.status_code == 502
    assert response.json() == {
        "error": "llm_upstream_error",
        "request_id": response.headers["X-Request-ID"],
    }
    assert len(stub.messages.calls) == 1
    assert clock.sleeps == []


def test_analyze_transient_error_then_success_reports_attempts():
    llm, stub, _ = make_client([status_error(529), make_message()])
    app.dependency_overrides[get_llm_client] = lambda: llm
    response = client.post("/jobs/analyze", json=VALID_POSTING)
    assert response.status_code == 200
    meta = response.json()["meta"]
    assert meta["attempts"] == 2
    assert meta["model"] == "claude-haiku-5-5"
    assert meta["cost_usd"] == 0.0002


def test_analyze_returns_normalized_skills():
    messy = FAKE_REQUIREMENTS.model_copy(
        update={
            "required_skills": [" postgres", "PostgreSQL", "", "k8s", "Python"],
            "nice_to_have": ["python", "ts", "  "],
        }
    )

    class MessyFake(FakeLLMClient):
        def extract_job_requirements(self, description):
            return LLMExtraction(requirements=messy, meta=FAKE_META)

    app.dependency_overrides[get_llm_client] = lambda: MessyFake()
    response = client.post("/jobs/analyze", json=VALID_POSTING)
    assert response.status_code == 200
    requirements = response.json()["requirements"]
    assert requirements["required_skills"] == ["PostgreSQL", "Kubernetes", "Python"]
    assert requirements["nice_to_have"] == ["TypeScript"]
    assert set(response.json()) == {
        "title", "company", "location", "description_word_count", "status",
        "requirements", "meta",
    }  # fmt: skip
