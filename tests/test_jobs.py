from fastapi.testclient import TestClient

from app.main import app, get_llm_client
from tests.conftest import FakeLLMClient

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
