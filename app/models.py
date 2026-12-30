from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class JobPostingIn(BaseModel):
    title: str = Field(min_length=3)
    company: str = Field(min_length=1)
    location: str | None = None
    description: str = Field(min_length=50)


class JobRequirements(BaseModel):
    required_skills: list[str]
    nice_to_have: list[str]
    years_experience: int | None
    seniority: str | None
    remote_policy: str | None


class LLMCallMeta(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None when the model is missing from the pricing table
    latency_ms: float  # whole call, including retries and backoff waits
    attempts: int


class JobAnalysisOut(BaseModel):
    title: str
    company: str
    location: str | None
    description_word_count: int
    status: str
    requirements: JobRequirements
    meta: LLMCallMeta


class JobIngestOut(BaseModel):
    posting_id: int
    chunk_count: int
    meta: LLMCallMeta  # the extraction call; embedding calls are logged, not returned


class SearchFilters(BaseModel):
    """Conditions on the posting itself; None means no filter."""

    remote_policy: str | None = None
    max_years_experience: int | None = Field(default=None, ge=0)
    skill: NonEmptyStr | None = None


class JobSearchIn(SearchFilters):
    query: NonEmptyStr
    top_k: int = Field(default=5, ge=1, le=50)


class JobSearchResult(BaseModel):
    posting_id: int
    title: str
    company: str
    location: str | None
    seniority: str | None
    remote_policy: str | None
    required_skills: list[str]
    content: str  # the posting's best-matching chunk
    similarity: float  # 1 - cosine distance


class JobSearchOut(BaseModel):
    results: list[JobSearchResult]  # best first, one per posting
