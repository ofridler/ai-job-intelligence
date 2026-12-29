"""Persistence for ingested postings. Plain SQL via psycopg, no ORM."""

from typing import Protocol

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from app.models import JobPostingIn, JobRequirements


class PostingRepository(Protocol):
    def save_posting(
        self,
        posting: JobPostingIn,
        requirements: JobRequirements,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> int: ...


class PostgresPostingRepository:
    """Connects per call (no pool yet), so no connection is held while the
    LLM and embeddings calls run. Posting and chunks commit together or not at all."""

    def __init__(self, database_url: str, connect_timeout: int = 5) -> None:
        self._database_url = database_url
        self._connect_timeout = connect_timeout

    def connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self._database_url, connect_timeout=self._connect_timeout)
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
