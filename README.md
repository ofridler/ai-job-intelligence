# ai-job-intelligence

[![CI](https://github.com/ofridler/ai-job-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/ofridler/ai-job-intelligence/actions/workflows/ci.yml)

A service, in early development, that will collect and analyse job postings with AI.
Set up: `uv sync`. Run the server locally: `uv run uvicorn app.main:app --reload`.
Run the tests: `uv run pytest`.

## Local database
Postgres 17 with pgvector runs in Docker (dev credentials `app`/`app`, override with
`POSTGRES_USER` / `POSTGRES_PASSWORD`). Data lives in the `pgdata` volume.

```sh
docker compose up -d                      # start, then wait for "healthy": docker compose ps
uv run python -m scripts.apply_schema     # create tables and indexes (safe to re-run)
uv run pytest -m integration              # DB tests; skipped when no database is reachable
docker compose down                       # stop (data kept)
docker compose down -v                    # stop and delete the data volume
```

`POST /jobs/ingest` also needs `EMBEDDING_API_KEY` (Voyage) in `.env`; see `.env.example`.

See [docs/architecture.md](docs/architecture.md) for design decisions and what comes next.
