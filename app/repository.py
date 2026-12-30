"""Persistence for ingested postings. Plain SQL via psycopg, no ORM."""

from typing import Protocol

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import class_row, dict_row

from app.models import (
    JobPostingIn,
    JobPostingRecord,
    JobRequirements,
    JobSearchResult,
    SearchFilters,
)

# Filters run before ranking, and the ranking is exact. The HNSW index is not used:
# it filters after its approximate scan, so a selective filter could return fewer
# than top_k postings. A NULL years_experience never satisfies a maximum.
_SEARCH_SQL = """
WITH best_chunks AS (
    SELECT DISTINCT ON (p.id)
        p.id AS posting_id, p.title, p.company, p.location, p.seniority,
        p.remote_policy, p.required_skills, c.content,
        c.embedding <=> %(embedding)s AS distance
    FROM job_postings p
    JOIN job_chunks c ON c.posting_id = p.id
    WHERE (%(remote_policy)s::text IS NULL OR p.remote_policy = %(remote_policy)s::text)
      AND (%(max_years)s::bigint IS NULL OR p.years_experience <= %(max_years)s::bigint)
      AND (%(skill)s::text IS NULL OR EXISTS (
          SELECT 1 FROM unnest(p.required_skills) AS s WHERE lower(s) = lower(%(skill)s::text)
      ))
    ORDER BY p.id, distance, c.chunk_index
)
SELECT posting_id, title, company, location, seniority, remote_policy,
       required_skills, content, 1 - distance AS similarity
FROM best_chunks
ORDER BY distance, posting_id
LIMIT %(top_k)s
"""


class PostingRepository(Protocol):
    def save_posting(
        self,
        posting: JobPostingIn,
        requirements: JobRequirements,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> int: ...

    def search(
        self, embedding: list[float], top_k: int, filters: SearchFilters
    ) -> list[JobSearchResult]:
        """Postings that pass the filters, each with its closest chunk, best first."""
        ...

    def get_posting(self, posting_id: int) -> JobPostingRecord | None: ...


class PostgresPostingRepository:
    """Connects per call (no pool yet), so no connection is held while the
    LLM and embeddings calls run. Posting and chunks commit together or not at all."""

    def __init__(
        self, database_url: str, connect_timeout: int = 5, read_only: bool = False
    ) -> None:
        self._database_url = database_url
        self._connect_timeout = connect_timeout
        self._read_only = read_only  # Postgres itself then rejects every write

    def connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self._database_url, connect_timeout=self._connect_timeout)
        if self._read_only:
            conn.read_only = True  # must be set before the first query
        register_vector(conn)
        return conn

    def save_posting(
        self,
        posting: JobPostingIn,
        requirements: JobRequirements,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO job_postings (
                    title, company, location, description, required_skills,
                    nice_to_have, years_experience, seniority, remote_policy
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    posting.title,
                    posting.company,
                    posting.location,
                    posting.description,
                    requirements.required_skills,
                    requirements.nice_to_have,
                    requirements.years_experience,
                    requirements.seniority,
                    requirements.remote_policy,
                ),
            )
            row = cur.fetchone()
            if row is None:
                raise RuntimeError("INSERT ... RETURNING id returned no row")
            posting_id = int(row[0])
            cur.executemany(
                """
                INSERT INTO job_chunks (posting_id, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s)
                """,
                [
                    (posting_id, index, content, Vector(embedding))
                    for index, (content, embedding) in enumerate(
                        zip(chunks, embeddings, strict=True)
                    )
                ],
            )
        return posting_id

    def search(
        self, embedding: list[float], top_k: int, filters: SearchFilters
    ) -> list[JobSearchResult]:
        with self.connect() as conn, conn.cursor(row_factory=class_row(JobSearchResult)) as cur:
            cur.execute(
                _SEARCH_SQL,
                {
                    "embedding": Vector(embedding),
                    "remote_policy": filters.remote_policy,
                    "max_years": filters.max_years_experience,
                    "skill": filters.skill,
                    "top_k": top_k,
                },
            )
            return cur.fetchall()

    def get_posting(self, posting_id: int) -> JobPostingRecord | None:
        with self.connect() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT title, company, location, description, required_skills,
                       nice_to_have, years_experience, seniority, remote_policy
                FROM job_postings WHERE id = %s
                """,
                (posting_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return JobPostingRecord(
            posting_id=posting_id,
            requirements=JobRequirements.model_validate(row),
            title=row["title"],
            company=row["company"],
            location=row["location"],
            description=row["description"],
        )
