import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response

from app.agent import (
    AgentInvalidAnswerError,
    AgentMaxStepsError,
    PostingNotFoundError,
    run_job_fit,
)
from app.chunking import chunk_words
from app.config import Settings, get_settings
from app.embeddings import (
    EmbeddingsClient,
    EmbeddingsNotConfiguredError,
    EmbeddingsRequestError,
    VoyageEmbeddingsClient,
)
from app.llm import (
    AgentLLM,
    AnthropicLLMClient,
    LLMClient,
    LLMNotConfiguredError,
    LLMRequestError,
)
from app.logging_config import setup_logging
from app.models import (
    JobAnalysisOut,
    JobFitIn,
    JobFitOut,
    JobIngestOut,
    JobPostingIn,
    JobSearchIn,
    JobSearchOut,
)
from app.repository import PostgresPostingRepository, PostingRepository
from app.search import search_postings
from app.skills import normalize_requirements

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger("app.request")

app = FastAPI(title=settings.app_name)


@app.middleware("http")
async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    start = time.perf_counter()
    status = 500  # stays 500 if call_next raises
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        # Never log bodies, headers or settings here.
        logger.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "request_id": request_id,
            },
        )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Runs in Starlette's outermost middleware, outside request_context,
    # so set the header here too. The traceback goes to logs only.
    request_id = getattr(request.state, "request_id", None)
    logging.getLogger("app.error").exception(
        "unhandled_exception", extra={"request_id": request_id}
    )
    headers = {"X-Request-ID": request_id} if request_id else None
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "request_id": request_id},
        headers=headers,
    )


def _error_response(request: Request, status_code: int, error: str) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    return JSONResponse(status_code=status_code, content={"error": error, "request_id": request_id})


async def llm_not_configured_handler(request: Request, exc: Exception) -> JSONResponse:
    return _error_response(request, 503, "llm_not_configured")


async def llm_request_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return _error_response(request, 502, "llm_upstream_error")


app.add_exception_handler(Exception, unhandled_exception_handler)
app.add_exception_handler(LLMNotConfiguredError, llm_not_configured_handler)


async def embeddings_not_configured_handler(request: Request, exc: Exception) -> JSONResponse:
    return _error_response(request, 503, "embeddings_not_configured")


async def embeddings_request_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return _error_response(request, 502, "embeddings_upstream_error")


app.add_exception_handler(LLMRequestError, llm_request_error_handler)
app.add_exception_handler(EmbeddingsNotConfiguredError, embeddings_not_configured_handler)
app.add_exception_handler(EmbeddingsRequestError, embeddings_request_error_handler)


async def posting_not_found_handler(request: Request, exc: Exception) -> JSONResponse:
    return _error_response(request, 404, "posting_not_found")


async def agent_max_steps_handler(request: Request, exc: Exception) -> JSONResponse:
    return _error_response(request, 502, "agent_max_steps_exceeded")


async def agent_invalid_answer_handler(request: Request, exc: Exception) -> JSONResponse:
    return _error_response(request, 502, "agent_invalid_answer")


app.add_exception_handler(PostingNotFoundError, posting_not_found_handler)
app.add_exception_handler(AgentMaxStepsError, agent_max_steps_handler)
app.add_exception_handler(AgentInvalidAnswerError, agent_invalid_answer_handler)


@lru_cache
def _anthropic_client(api_key: str, model: str) -> AnthropicLLMClient:
    return AnthropicLLMClient(api_key=api_key, model=model)


def _configured_llm(settings: Settings) -> AnthropicLLMClient:
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value():
        raise LLMNotConfiguredError("LLM API key is not configured")
    return _anthropic_client(settings.llm_api_key.get_secret_value(), settings.llm_model)


def get_llm_client(settings: Annotated[Settings, Depends(get_settings)]) -> LLMClient:
    return _configured_llm(settings)


def get_agent_llm(settings: Annotated[Settings, Depends(get_settings)]) -> AgentLLM:
    return _configured_llm(settings)


@lru_cache
def _voyage_client(api_key: str, model: str) -> VoyageEmbeddingsClient:
    return VoyageEmbeddingsClient(api_key=api_key, model=model)


def get_embeddings_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EmbeddingsClient:
    if settings.embedding_api_key is None or not settings.embedding_api_key.get_secret_value():
        raise EmbeddingsNotConfiguredError("embeddings API key is not configured")
    return _voyage_client(settings.embedding_api_key.get_secret_value(), settings.embedding_model)


def get_repository(settings: Annotated[Settings, Depends(get_settings)]) -> PostingRepository:
    return PostgresPostingRepository(settings.database_url.get_secret_value())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/jobs/analyze", response_model=JobAnalysisOut)
def analyze_job(
    posting: JobPostingIn, llm: Annotated[LLMClient, Depends(get_llm_client)]
) -> JobAnalysisOut:
    extraction = llm.extract_job_requirements(posting.description)
    return JobAnalysisOut(
        title=posting.title,
        company=posting.company,
        location=posting.location,
        description_word_count=len(posting.description.split()),
        status="received",
        requirements=normalize_requirements(extraction.requirements),
        meta=extraction.meta,
    )


@app.post("/jobs/ingest", response_model=JobIngestOut, status_code=201)
def ingest_job(
    posting: JobPostingIn,
    llm: Annotated[LLMClient, Depends(get_llm_client)],
    embeddings: Annotated[EmbeddingsClient, Depends(get_embeddings_client)],
    repository: Annotated[PostingRepository, Depends(get_repository)],
) -> JobIngestOut:
    # Every upstream call happens before the single DB transaction, so a failed
    # extraction or embedding call leaves nothing half-stored.
    extraction = llm.extract_job_requirements(posting.description)
    requirements = normalize_requirements(extraction.requirements)
    chunks = chunk_words(posting.description)
    vectors = embeddings.embed_documents(chunks)
    posting_id = repository.save_posting(posting, requirements, chunks, vectors)
    return JobIngestOut(posting_id=posting_id, chunk_count=len(chunks), meta=extraction.meta)


@app.post("/jobs/search", response_model=JobSearchOut)
def search_jobs(
    search: JobSearchIn,
    embeddings: Annotated[EmbeddingsClient, Depends(get_embeddings_client)],
    repository: Annotated[PostingRepository, Depends(get_repository)],
) -> JobSearchOut:
    return JobSearchOut(results=search_postings(search, embeddings, repository))


@app.post("/agent/job-fit", response_model=JobFitOut)
def job_fit(
    request: JobFitIn,
    llm: Annotated[AgentLLM, Depends(get_agent_llm)],
    embeddings: Annotated[EmbeddingsClient, Depends(get_embeddings_client)],
    repository: Annotated[PostingRepository, Depends(get_repository)],
) -> JobFitOut:
    return run_job_fit(request, llm, embeddings, repository)
