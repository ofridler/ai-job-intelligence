from fastapi import FastAPI

from app.models import JobAnalysisOut, JobPostingIn

app = FastAPI()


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
