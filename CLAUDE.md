# ai-job-intelligence

An API service for collecting and analysing job-market data with AI.
Built with FastAPI and managed with uv.

## Commands
- Run tests: `uv run pytest`
- Lint and format: `uv run ruff check --fix && uv run ruff format`
- Type check: `uv run mypy app scripts`
- Run server: `uv run uvicorn app.main:app --reload`

## Rules
- Every change needs a passing test.
