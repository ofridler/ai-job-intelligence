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

`POST /jobs/ingest` and `POST /jobs/search` also need `EMBEDDING_API_KEY` (Voyage) in `.env`; see `.env.example`.

## Search
Find ingested postings by meaning, optionally narrowed by filters:

```sh
curl -X POST http://localhost:8000/jobs/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "backend role building data pipelines",
    "top_k": 3,
    "remote_policy": "remote",
    "max_years_experience": 5,
    "skill": "python"
  }'
```

```json
{
  "results": [
    {
      "posting_id": 12,
      "title": "Backend Engineer",
      "company": "Acme",
      "location": "Tel Aviv",
      "seniority": "mid",
      "remote_policy": "remote",
      "required_skills": ["Python", "PostgreSQL"],
      "content": "You will build and run our ingestion pipelines...",
      "similarity": 0.71
    }
  ]
}
```

Results are best first, one per posting, with its closest chunk. Only `query` is required;
`top_k` defaults to 5 (max 50). `skill` matches a whole required skill, ignoring case.
`remote_policy` is an exact match. `max_years_experience` leaves out postings that do not
state their years of experience.

## Job-fit agent
An agent that reads a stored posting, compares it with a candidate and proposes one next step:

```sh
curl -X POST http://localhost:8000/agent/job-fit \
  -H "Content-Type: application/json" \
  -d '{
    "posting_id": 3,
    "profile_skills": ["Python", "PostgreSQL", "Docker"],
    "years_experience": 4,
    "preferences": "Hybrid, near Tel Aviv, no on-call"
  }'
```

The response has `fit_summary`, `matched_skills`, `missing_skills`, `risks`, `proposed_action`,
`trace` (the tool calls, in order) and `meta` (`total_tokens`, `total_cost_usd`, `steps_used`).
The proposed action is only text with `requires_approval: true`: the service never executes it.
Needs both API keys. The agent stops with `502 agent_max_steps_exceeded` after 6 model calls.

## Search evaluation
To score search against labelled queries (manual, makes a real Voyage call):
`uv run python -m scripts.eval_retrieval`. Results are in
[docs/retrieval-eval.md](docs/retrieval-eval.md).

See [docs/architecture.md](docs/architecture.md) for design decisions and what comes next.
