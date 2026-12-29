# Architecture

## Purpose and current state
ai-job-intelligence will become a service that ingests job postings and uses LLMs to
extract structure, compare postings and answer questions about the job market.

Today it is the skeleton: `GET /health` and `POST /jobs/analyze`. The analyze endpoint
validates a posting and returns a word count with `status="received"`. No LLM is called
yet; the endpoint fixes the request and response contract first.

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
- **CI gates.** GitHub Actions runs ruff check, ruff format --check, mypy (on `app/`,
  `disallow_untyped_defs`) and pytest on every push to main and every PR. Every change
  needs a passing test.

## What comes next
1. **LLM extraction:** turn a raw posting into structured fields (skills, seniority,
   salary, remote policy), validated by a Pydantic output model.
2. **RAG:** store postings with embeddings and answer questions grounded in them.
3. **Agent + MCP:** an agent that uses retrieval and analysis as tools, exposed over MCP.
4. **Evals:** a labelled set of postings and automated checks on extraction quality,
   run in CI before model or prompt changes ship.

## Deliberately not built yet
- **Database and persistence:** nothing needs storing until extraction exists.
- **LLM client:** the contract comes first; the key setting is already in place.
- **Auth, rate limiting:** no external users yet.
- **Docker and deployment:** runs locally and in CI; packaging comes with a real deploy target.
- **Background jobs, caching, metrics and tracing:** add when load or latency calls for them.
- **App factory (`create_app()`):** a single module-level app is enough while tests share it.
