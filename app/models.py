from pydantic import BaseModel, Field


class JobPostingIn(BaseModel):
    title: str = Field(min_length=3)
    company: str = Field(min_length=1)
    location: str | None = None
    description: str = Field(min_length=50)


class JobAnalysisOut(BaseModel):
    title: str
    company: str
    location: str | None
    description_word_count: int
    status: str
