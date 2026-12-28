from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

# 14 words, 72 characters.
DESCRIPTION = "We are hiring a backend engineer to build Python APIs for our data team."

VALID_POSTING = {
    "title": "Backend Engineer",
    "company": "Acme",
    "location": "Remote",
    "description": DESCRIPTION,
}


def test_analyze_valid_posting():
    response = client.post("/jobs/analyze", json=VALID_POSTING)
    assert response.status_code == 200
    assert response.json() == {
        "title": "Backend Engineer",
        "company": "Acme",
        "location": "Remote",
        "description_word_count": 14,
        "status": "received",
    }


def test_analyze_missing_title_returns_422():
    payload = {k: v for k, v in VALID_POSTING.items() if k != "title"}
    response = client.post("/jobs/analyze", json=payload)
    assert response.status_code == 422


def test_analyze_short_description_returns_422():
    payload = {**VALID_POSTING, "description": "x" * 49}
    response = client.post("/jobs/analyze", json=payload)
    assert response.status_code == 422
