"""Runs against the docker compose database; skipped when it is not reachable.

docker compose up -d && uv run pytest -m integration
"""

from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app, get_repository
from app.models import JobPostingIn
from app.repository import PostgresPostingRepository
from scripts.apply_schema import apply_schema
from tests.conftest import FAKE_REQUIREMENTS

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
