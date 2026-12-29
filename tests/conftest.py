from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from app.config import Settings, get_settings
from app.embeddings import EMBEDDING_DIM, EmbeddingsRequestError
from app.llm import LLMExtraction, LLMRequestError
from app.main import app, get_embeddings_client, get_llm_client, get_repository
from app.models import JobPostingIn, JobRequirements, LLMCallMeta

FAKE_REQUIREMENTS = JobRequirements(
    required_skills=["Python", "FastAPI"],
    nice_to_have=["Docker"],
    years_experience=3,
    seniority="mid",
    remote_policy="remote",
)
FAKE_META = LLMCallMeta(
    model="fake-model",
    input_tokens=100,
    output_tokens=50,
    cost_usd=0.000035,
    latency_ms=12.5,
    attempts=1,
)


class FakeLLMClient:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []

    def extract_job_requirements(self, description: str) -> LLMExtraction:
        self.calls.append(description)
        if self.fail:
            raise LLMRequestError("fake failure")
        return LLMExtraction(requirements=FAKE_REQUIREMENTS, meta=FAKE_META)


class FakeEmbeddingsClient:
    """Deterministic vectors: element 0 is the text's word count, so tests can
    tell which chunk a vector belongs to. Records the input_type of every call."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    def _vector(self, text: str) -> list[float]:
        return [float(len(text.split()))] + [0.0] * (EMBEDDING_DIM - 1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(("document", texts))
        if self.fail:
            raise EmbeddingsRequestError("fake embeddings failure")
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(("query", [text]))
        if self.fail:
            raise EmbeddingsRequestError("fake embeddings failure")
        return self._vector(text)


@dataclass
class StoredPosting:
    posting: JobPostingIn
    requirements: JobRequirements
    chunks: list[str]
    embeddings: list[list[float]]


class InMemoryPostingRepository:
    def __init__(self) -> None:
        self.postings: dict[int, StoredPosting] = {}

    def save_posting(
        self,
        posting: JobPostingIn,
        requirements: JobRequirements,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> int:
        posting_id = len(self.postings) + 1
        self.postings[posting_id] = StoredPosting(posting, requirements, chunks, embeddings)
        return posting_id


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def fake_embeddings() -> FakeEmbeddingsClient:
    return FakeEmbeddingsClient()


@pytest.fixture
def memory_repo() -> InMemoryPostingRepository:
    return InMemoryPostingRepository()


@pytest.fixture(autouse=True)
def _isolate_dependencies(
    fake_llm: FakeLLMClient,
    fake_embeddings: FakeEmbeddingsClient,
    memory_repo: InMemoryPostingRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """No test talks to a real LLM, Voyage or database: clients are faked, and
    settings carry no keys, so a test that drops a fake gets a 503, never a network call."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_embeddings_client] = lambda: fake_embeddings
    app.dependency_overrides[get_repository] = lambda: memory_repo
    yield
    app.dependency_overrides.clear()
