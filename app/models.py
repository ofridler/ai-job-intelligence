from pydantic import BaseModel, Field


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
