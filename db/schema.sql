-- Idempotent: safe to apply repeatedly (uv run python -m scripts.apply_schema).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS job_postings (
    id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    title            TEXT NOT NULL,
    company          TEXT NOT NULL,
    location         TEXT,
    description      TEXT NOT NULL,
    required_skills  TEXT[] NOT NULL DEFAULT '{}',
    nice_to_have     TEXT[] NOT NULL DEFAULT '{}',
    years_experience INTEGER,
    seniority        TEXT,
    remote_policy    TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS job_chunks (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    posting_id  BIGINT NOT NULL REFERENCES job_postings (id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(1024) NOT NULL,
    UNIQUE (posting_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS job_chunks_embedding_hnsw
    ON job_chunks USING hnsw (embedding vector_cosine_ops);
