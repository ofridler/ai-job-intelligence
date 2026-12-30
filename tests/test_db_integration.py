"""Runs against the docker compose database; skipped when it is not reachable.

docker compose up -d && uv run pytest -m integration
"""

from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app, get_repository
from app.models import JobPostingIn, JobRequirements, SearchFilters
from app.repository import PostgresPostingRepository
from scripts.apply_schema import apply_schema
from tests.conftest import FAKE_REQUIREMENTS, unit_vector

pytestmark = pytest.mark.integration

client = TestClient(app)

DESCRIPTION = (
    " ".join(["python"] * 300) + "\n\n" + " ".join(["fastapi"] * 250)
)  # two chunks with the defaults


@pytest.fixture(scope="module")
def database_url() -> str:
    # Settings() reads .env, so a DATABASE_URL there or in the environment is used.
    url = Settings().database_url.get_secret_value()
    try:
        psycopg.connect(url, connect_timeout=2).close()
    except psycopg.OperationalError:
        pytest.skip("no database reachable (start it with: docker compose up -d)")
    apply_schema(url)
    return url


@pytest.fixture
def pg_repo(database_url: str) -> Iterator[PostgresPostingRepository]:
    repo = PostgresPostingRepository(database_url)
    app.dependency_overrides[get_repository] = lambda: repo
    yield repo
    with repo.connect() as conn:
        conn.execute("DELETE FROM job_postings WHERE title = %s", ("Integration Test Posting",))


def test_schema_apply_is_idempotent(database_url):
    apply_schema(database_url)  # a second run must not fail


def test_ingest_persists_posting_and_chunks(pg_repo):
    response = client.post(
        "/jobs/ingest",
        json={"title": "Integration Test Posting", "company": "Acme", "description": DESCRIPTION},
    )
    assert response.status_code == 201
    posting_id = response.json()["posting_id"]

    with pg_repo.connect() as conn:
        row = conn.execute(
            "SELECT title, location, required_skills, nice_to_have, years_experience, "
            "seniority, remote_policy, created_at IS NOT NULL FROM job_postings WHERE id = %s",
            (posting_id,),
        ).fetchone()
        assert row == (
            "Integration Test Posting",
            None,
            ["Python", "FastAPI"],
            ["Docker"],
            3,
            "mid",
            "remote",
            True,
        )
        chunks = conn.execute(
            "SELECT chunk_index, vector_dims(embedding), length(content) > 0 "
            "FROM job_chunks WHERE posting_id = %s ORDER BY chunk_index",
            (posting_id,),
        ).fetchall()
        assert chunks == [(0, 1024, True), (1, 1024, True)]

        # Chunks go with their posting.
        conn.execute("DELETE FROM job_postings WHERE id = %s", (posting_id,))
        remaining = conn.execute(
            "SELECT count(*) FROM job_chunks WHERE posting_id = %s", (posting_id,)
        ).fetchone()
        assert remaining == (0,)


def test_hnsw_cosine_index_exists(database_url):
    with psycopg.connect(database_url) as conn:
        row = conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'job_chunks_embedding_hnsw'"
        ).fetchone()
    assert row is not None
    assert "hnsw" in row[0] and "vector_cosine_ops" in row[0]


def test_mismatched_chunks_store_nothing(pg_repo):
    posting = JobPostingIn(title="Integration Test Posting", company="Acme", description="x" * 60)
    with pytest.raises(psycopg.DataError):
        # Wrong vector dimension fails the chunk insert; the posting row must roll back too.
        pg_repo.save_posting(posting, FAKE_REQUIREMENTS, ["chunk"], [[0.1] * 3])
    with pg_repo.connect() as conn:
        count = conn.execute(
            "SELECT count(*) FROM job_postings WHERE title = %s", ("Integration Test Posting",)
        ).fetchone()
    assert count == (0,)


# A label no real posting has, so rows already in the dev database never match.
SEARCH_POLICY = "integration-test-policy"


def _save(repo, similarities, *, years=3, skills=("Python",), policy=SEARCH_POLICY):
    """Store a posting with one chunk per similarity to the query unit_vector(1.0)."""
    return repo.save_posting(
        JobPostingIn(title="Integration Test Posting", company="Acme", description="x" * 60),
        JobRequirements(
            required_skills=list(skills),
            nice_to_have=[],
            years_experience=years,
            seniority="mid",
            remote_policy=policy,
        ),
        [f"chunk {s}" for s in similarities],
        [unit_vector(s) for s in similarities],
    )


def _search(repo, top_k=50, **filters):
    return repo.search(
        unit_vector(1.0), top_k, SearchFilters(**{"remote_policy": SEARCH_POLICY, **filters})
    )


def test_search_ranks_dedupes_and_limits(pg_repo):
    low = _save(pg_repo, [0.1, 0.3])
    high = _save(pg_repo, [0.2, 0.9, 0.8])
    middle = _save(pg_repo, [0.5])

    results = _search(pg_repo)
    assert [r.posting_id for r in results] == [high, middle, low]
    assert [r.content for r in results] == ["chunk 0.9", "chunk 0.5", "chunk 0.3"]
    assert [r.similarity for r in results] == pytest.approx([0.9, 0.5, 0.3], abs=1e-5)
    assert results[0].model_dump(exclude={"posting_id", "content", "similarity"}) == {
        "title": "Integration Test Posting",
        "company": "Acme",
        "location": None,
        "seniority": "mid",
        "remote_policy": SEARCH_POLICY,
        "required_skills": ["Python"],
    }
    assert [r.posting_id for r in _search(pg_repo, top_k=2)] == [high, middle]


def test_search_filters(pg_repo):
    junior = _save(pg_repo, [0.5], years=2, skills=["Python", "PostgreSQL"])
    senior = _save(pg_repo, [0.9], years=8, skills=["JavaScript"])
    unknown = _save(pg_repo, [0.8], years=None, skills=["Java"])
    other = _save(pg_repo, [0.95], policy="integration-test-other")

    def ids(**filters):
        return [r.posting_id for r in _search(pg_repo, **filters)]

    assert ids() == [senior, unknown, junior]
    assert ids(remote_policy="integration-test-other") == [other]
    assert ids(max_years_experience=2) == [junior]
    assert ids(max_years_experience=8) == [senior, junior]
    assert ids(skill="postgresql") == [junior]
    assert ids(skill="JAVA") == [unknown]
    assert ids(skill="PYTHON", max_years_experience=1) == []
    # Filters apply before the limit: the best overall match must not use up the slot.
    assert ids(max_years_experience=2, top_k=1) == [junior]


def test_search_without_filters_runs(pg_repo):
    # Every parameter is NULL here. Real rows may match too, so only check the shape.
    _save(pg_repo, [1.0])
    results = pg_repo.search(unit_vector(1.0), 1, SearchFilters())
    assert len(results) == 1
    assert results[0].similarity == pytest.approx(1.0, abs=1e-5)


def test_get_posting_returns_the_stored_record(pg_repo):
    posting_id = _save(pg_repo, [0.5], years=None, skills=["Python", "Kafka"])
    record = pg_repo.get_posting(posting_id)
    assert record is not None
    assert record.model_dump() == {
        "posting_id": posting_id,
        "title": "Integration Test Posting",
        "company": "Acme",
        "location": None,
        "description": "x" * 60,
        "requirements": {
            "required_skills": ["Python", "Kafka"],
            "nice_to_have": [],
            "years_experience": None,
            "seniority": "mid",
            "remote_policy": SEARCH_POLICY,
        },
    }
    assert pg_repo.get_posting(2**40) is None


def test_read_only_repository_reads_but_cannot_write(pg_repo, database_url):
    posting = JobPostingIn(title="Integration Test Posting", company="Acme", description="x" * 60)
    vector = unit_vector(1.0)
    posting_id = pg_repo.save_posting(posting, FAKE_REQUIREMENTS, ["chunk"], [vector])

    read_only = PostgresPostingRepository(database_url, read_only=True)
    stored = read_only.get_posting(posting_id)
    assert stored is not None and stored.title == posting.title
    assert read_only.search(vector, 1, SearchFilters())
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        read_only.save_posting(posting, FAKE_REQUIREMENTS, ["chunk"], [vector])
