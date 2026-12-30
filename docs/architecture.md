# Architecture

## Purpose and current state
ai-job-intelligence will become a service that ingests job postings and uses LLMs to
extract structure, compare postings and answer questions about the job market.

Today: `GET /health`, `POST /jobs/analyze`, `POST /jobs/ingest`, `POST /jobs/search` and
`POST /agent/job-fit`, plus an MCP server for search. The analyze endpoint validates a posting,
asks Claude (Haiku 5.5 by default) to extract its requirements, and returns them with
call metadata: model, tokens, cost, latency and attempts.

## Decisions so far
- **FastAPI + Pydantic as the contract.** Request and response models (`app/models.py`)
  are the API's source of truth: validation, 422 errors and OpenAPI docs come from them.
  Later LLM output will be validated against Pydantic models in the same way.
- **uv.** One tool for Python version (`.python-version`), dependencies and the lock file.
  CI runs `uv sync --locked`, so local and CI environments match.
- **Settings from the environment.** `pydantic-settings` reads env vars and `.env`;
  `get_settings()` is cached. The LLM key is a `SecretStr`, so it is masked in reprs and
  logs. `.env` is git-ignored; `.env.example` documents the variables.
- **Structured JSON logs with request_id.** Every request gets a uuid4 hex ID, returned in
  `X-Request-ID` and written on one JSON log line with method, path, status and duration.
  Request bodies and secrets are never logged.
- **Uniform error format.** Unhandled exceptions return
  `500 {"error": "internal_error", "request_id": ...}`. Tracebacks go to logs only; the
  request_id links a user report to the log entry.
- **LLM behind a protocol.** `app/llm.py` defines `LLMClient`; the route gets one through
  `Depends`, so tests swap in fakes and CI never calls the API. A strict tool call
  (forced on Haiku 5.5; `tool_choice: auto` plus an instruction on models that reject
  forcing, such as Sonnet 5.6) returns the `JobRequirements` schema, which Pydantic
  validates. Haiku 5.5 is the default: see [model-selection.md](model-selection.md).
  SDK errors never reach the API layer: they become `LLMRequestError` (502), and a
  missing key is `LLMNotConfiguredError` (503).
- **Own retry loop, SDK retries off.** Up to 3 attempts within 60s, full-jitter
  exponential backoff (honouring `retry-after`), and only on 429, 5xx, timeouts and
  connection errors. The SDK's built-in retries also retry 408/409, have no total
  budget, hide the attempt count and cannot have their sleep injected for tests.
- **Cost per call.** A pricing table in code turns token usage into `cost_usd`, logged on
  every call and returned in `meta`. Unknown models report `null` rather than a guess.
- **Storage for RAG: Postgres + pgvector, plain SQL.** `POST /jobs/ingest` extracts and
  normalizes requirements, chunks the description, embeds the chunks with Voyage
  (`voyage-4-lite`, 1024 dims, `input_type="document"`; queries use `"query"`) and
  stores posting and chunks in one transaction. All upstream calls run before the
  transaction, so a failure stores nothing. One database holds both the structured
  fields and the vectors, so filters and similarity search can join. Schema is
  `db/schema.sql` (idempotent, applied by `scripts/apply_schema.py`); no ORM or migration
  tool until the schema starts changing. HNSW with cosine distance needs no training
  step, unlike IVFFlat. Chunks are ~400 words with 50 overlapping, packed by paragraph:
  most postings fit in one or two chunks. Embeddings sit behind an `EmbeddingsClient`
  protocol, like the LLM; tests use fakes and an in-memory repository, and DB tests are
  marked `integration` and skipped when no database is reachable (CI has none yet).
- **Search: SQL filters, then exact ranking.** `POST /jobs/search` embeds the query, filters
  `job_postings`, and ranks the remaining chunks by cosine distance, keeping each posting's
  best chunk. The scan is exact and does not use the HNSW index, which filters after its
  approximate scan and so could return fewer than `top_k` postings. Cost grows with the number of
  chunks that pass the filters; revisit (pgvector iterative scans) when it gets slow. Postings with
  unknown years are left out when a maximum is given. There is no keyword ranking yet.
- **Job-fit agent: hand-written loop, read-only tools.** `app/agent.py` lets the model choose among
  `get_posting`, `search_similar` (the same code as `/jobs/search`) and `compute_skill_gap`
  (deterministic). One step is one model call, 6 at most; at the limit, pending tool calls are not
  run and the request fails with 502. Tool errors go back to the model so it can recover.
  - Matched and missing skills in the response are computed in code from stored data, and an answer
    given without reading the posting is rejected.
  - The proposed action is never executed: no code does so, no tool writes anything, and the server
    sets `requires_approval`. That also limits what instructions hidden in a posting can do.
  - Extraction and agent calls share one retry, timeout and cost path in `app/llm.py`. There is no
    cap on the whole run, so the worst case is 6 steps of 60s each.
- **MCP server: separate process, read-only.** `app/mcp_server.py` exposes `search_jobs` (the same
  code as `/jobs/search`) and `get_posting` over stdio. `app/dependencies.py` holds the client setup
  it shares with the API, because importing `app.main` would send logs to stdout, which carries the
  protocol.
  - Its database sessions are read-only, so Postgres itself rejects writes.
  - Every failure becomes a fixed message, and logs get only the error type. psycopg quotes a
    malformed database URL, password included, so exception text is never passed on.
  - `top_k` stops at 10 (50 over HTTP), because results go into a model's context.
- **CI gates.** GitHub Actions runs ruff check, ruff format --check, mypy (on `app/`,
  `disallow_untyped_defs`) and pytest on every push to main and every PR. Every change
  needs a passing test.

## What comes next
1. **Richer extraction:** salary, location details and more fields, measured by evals.
2. **RAG answers:** answer questions grounded in the chunks that search returns; then a Postgres service in CI so integration tests run there.
3. **Evals:** a labelled set of postings and automated checks on extraction quality,
   run in CI before model or prompt changes ship.

## Deliberately not built yet
- **Connection pool, ORM, migration tool:** one connection per ingest is enough for now.
- **Prompt caching, streaming, async LLM calls:** prompts are short and calls are
  one-shot; revisit with volume or longer prompts.
- **Auth, rate limiting:** no external users yet.
- **App container and deployment:** Docker is only used for the local database;
  packaging the app comes with a real deploy target.
- **Background jobs, caching, metrics and tracing:** add when load or latency calls for them.
- **App factory (`create_app()`):** a single module-level app is enough while tests share it.
