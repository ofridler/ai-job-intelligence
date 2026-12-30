import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from app.config import Settings, get_settings
from app.embeddings import EMBEDDING_DIM, EmbeddingsRequestError
from app.llm import AgentTurn, LLMExtraction, LLMRequestError
from app.main import (
    app,
    get_agent_llm,
    get_embeddings_client,
    get_llm_client,
    get_repository,
)
from app.models import (
    JobPostingIn,
    JobPostingRecord,
    JobRequirements,
    JobSearchResult,
    LLMCallMeta,
    SearchFilters,
)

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


class FakeAgentLLM:
    """Replays a script of turns and records the messages each call received."""

    def __init__(self, script: list[AgentTurn | Exception] | None = None) -> None:
        self.script = script or []
        self.calls: list[list[Any]] = []

    def next_turn(self, system, messages, tools, answer_schema) -> AgentTurn:
        self.calls.append(list(messages))
        turn = self.script[len(self.calls) - 1]
        if isinstance(turn, Exception):
            raise turn
        return turn


class FakeEmbeddingsClient:
    """Deterministic vectors: element 0 is the text's word count, so tests can
    tell which chunk a vector belongs to. Records the input_type of every call."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []
        self.query_vector: list[float] | None = None  # set by search tests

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
        return self.query_vector or self._vector(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))


def unit_vector(similarity: float) -> list[float]:
    """A vector whose cosine similarity to unit_vector(1.0) is `similarity`."""
    return [similarity, math.sqrt(1 - similarity**2)] + [0.0] * (EMBEDDING_DIM - 2)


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

    def search(
        self, embedding: list[float], top_k: int, filters: SearchFilters
    ) -> list[JobSearchResult]:
        """Same contract as the SQL in PostgresPostingRepository.search."""
        results = []
        for posting_id, stored in self.postings.items():
            req = stored.requirements
            if filters.remote_policy is not None and req.remote_policy != filters.remote_policy:
                continue
            if filters.max_years_experience is not None and (
                req.years_experience is None or req.years_experience > filters.max_years_experience
            ):
                continue
            if filters.skill is not None and filters.skill.lower() not in {
                s.lower() for s in req.required_skills
            }:
                continue
            similarity, content = max(
                (
                    (cosine_similarity(embedding, vector), chunk)
                    for chunk, vector in zip(stored.chunks, stored.embeddings, strict=True)
                ),
                key=lambda pair: pair[0],
            )
            results.append(
                JobSearchResult(
                    posting_id=posting_id,
                    title=stored.posting.title,
                    company=stored.posting.company,
                    location=stored.posting.location,
                    seniority=req.seniority,
                    remote_policy=req.remote_policy,
                    required_skills=req.required_skills,
                    content=content,
                    similarity=similarity,
                )
            )
        results.sort(key=lambda r: (-r.similarity, r.posting_id))
        return results[:top_k]

    def get_posting(self, posting_id: int) -> JobPostingRecord | None:
        stored = self.postings.get(posting_id)
        if stored is None:
            return None
        return JobPostingRecord(
            posting_id=posting_id,
            title=stored.posting.title,
            company=stored.posting.company,
            location=stored.posting.location,
            description=stored.posting.description,
            requirements=stored.requirements,
        )


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def fake_agent_llm() -> FakeAgentLLM:
    return FakeAgentLLM()


@pytest.fixture
def fake_embeddings() -> FakeEmbeddingsClient:
    return FakeEmbeddingsClient()


@pytest.fixture
def memory_repo() -> InMemoryPostingRepository:
    return InMemoryPostingRepository()


@pytest.fixture(autouse=True)
def _isolate_dependencies(
    fake_llm: FakeLLMClient,
    fake_agent_llm: FakeAgentLLM,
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
    app.dependency_overrides[get_agent_llm] = lambda: fake_agent_llm
    app.dependency_overrides[get_embeddings_client] = lambda: fake_embeddings
    app.dependency_overrides[get_repository] = lambda: memory_repo
    yield
    app.dependency_overrides.clear()
