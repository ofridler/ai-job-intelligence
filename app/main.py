import logging
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from app.config import get_settings
from app.logging_config import setup_logging
from app.models import JobAnalysisOut, JobPostingIn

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


app.add_exception_handler(Exception, unhandled_exception_handler)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/jobs/analyze", response_model=JobAnalysisOut)
def analyze_job(posting: JobPostingIn) -> JobAnalysisOut:
    return JobAnalysisOut(
        title=posting.title,
        company=posting.company,
        location=posting.location,
        description_word_count=len(posting.description.split()),
        status="received",
    )
