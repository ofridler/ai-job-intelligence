from fastapi.testclient import TestClient

from app.chunking import chunk_words
from app.config import Settings
from app.llm import LLMExtraction
from app.main import app, get_embeddings_client, get_llm_client, get_repository
from app.models import JobRequirements
from app.repository import PostgresPostingRepository
from tests.conftest import FAKE_META, FakeEmbeddingsClient, FakeLLMClient

client = TestClient(app)

# Two paragraphs, 300 + 250 words: two chunks with the 400/50 defaults.
LONG_DESCRIPTION = " ".join(["python"] * 300) + "\n\n" + " ".join(["fastapi"] * 250)

POSTING = {
    "title": "Backend Engineer",
    "company": "Acme",
    "location": "Tel Aviv",
    "description": LONG_DESCRIPTION,
}


def test_ingest_stores_normalized_fields_and_chunks(fake_llm, fake_embeddings, memory_repo):
    messy = JobRequirements(
        required_skills=[" postgres", "PostgreSQL", "k8s", "Python"],
        nice_to_have=["python", "ts", " "],
        years_experience=4,
        seniority="senior",
        remote_policy="hybrid",
    )

    class MessyFake(FakeLLMClient):
        def extract_job_requirements(self, description):
            return LLMExtraction(requirements=messy, meta=FAKE_META)

    app.dependency_overrides[get_llm_client] = lambda: MessyFake()
    response = client.post("/jobs/ingest", json=POSTING)

    assert response.status_code == 201
    body = response.json()
    assert body["posting_id"] == 1
    assert body["chunk_count"] == 2
    assert body["meta"] == FAKE_META.model_dump()
    assert set(body) == {"posting_id", "chunk_count", "meta"}

    stored = memory_repo.postings[1]
    assert stored.posting.title == "Backend Engineer"
    assert stored.posting.description == LONG_DESCRIPTION
    assert stored.requirements.required_skills == ["PostgreSQL", "Kubernetes", "Python"]
    assert stored.requirements.nice_to_have == ["TypeScript"]
    assert (stored.requirements.years_experience, stored.requirements.seniority) == (4, "senior")
    assert stored.chunks == chunk_words(LONG_DESCRIPTION)
    # Each stored vector belongs to its own chunk (the fake encodes word count).
    assert [v[0] for v in stored.embeddings] == [300.0, 300.0]
    assert fake_embeddings.calls == [("document", stored.chunks)]


def test_ingest_short_description_is_one_chunk(fake_llm, memory_repo):
    payload = {**POSTING, "description": "We need a backend engineer who writes Python APIs daily."}
    response = client.post("/jobs/ingest", json=payload)
    assert response.status_code == 201
    assert response.json()["chunk_count"] == 1
    assert fake_llm.calls == [payload["description"]]


def test_ingest_validation_returns_422(memory_repo):
    response = client.post("/jobs/ingest", json={**POSTING, "description": "too short"})
    assert response.status_code == 422
    assert memory_repo.postings == {}


def test_ingest_without_embedding_key_returns_503(memory_repo):
    del app.dependency_overrides[get_embeddings_client]
    response = client.post("/jobs/ingest", json=POSTING)
    assert response.status_code == 503
    assert response.json() == {
        "error": "embeddings_not_configured",
        "request_id": response.headers["X-Request-ID"],
    }
    assert memory_repo.postings == {}


def test_ingest_embedding_failure_returns_502_and_stores_nothing(memory_repo):
    app.dependency_overrides[get_embeddings_client] = lambda: FakeEmbeddingsClient(fail=True)
    response = client.post("/jobs/ingest", json=POSTING)
    assert response.status_code == 502
    assert response.json() == {
        "error": "embeddings_upstream_error",
        "request_id": response.headers["X-Request-ID"],
    }
    assert "fake embeddings failure" not in response.text
    assert memory_repo.postings == {}


def test_ingest_llm_failure_returns_502_and_skips_embeddings(fake_embeddings, memory_repo):
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient(fail=True)
    response = client.post("/jobs/ingest", json=POSTING)
    assert response.status_code == 502
    assert response.json()["error"] == "llm_upstream_error"
    assert fake_embeddings.calls == []
    assert memory_repo.postings == {}


def test_real_repository_dependency_does_not_connect_eagerly():
    # Building the repository must not open a connection: that happens on save,
    # after the LLM and embeddings calls. No database is running here.
    repo = get_repository(Settings(_env_file=None))
    assert isinstance(repo, PostgresPostingRepository)
