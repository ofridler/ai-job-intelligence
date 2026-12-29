from collections.abc import Iterator

import pytest

from app.config import Settings, get_settings
from app.llm import LLMExtraction, LLMRequestError
from app.main import app, get_llm_client
from app.models import JobRequirements, LLMCallMeta

FAKE_REQUIREMENTS = JobRequirements(
    required_skills=["Python", "FastAPI"],
    nice_to_have=["Docker"],
    years_experience=3,
    seniority="mid",
    remote_policy="remote",
)
FAKE_META = LLMCallMeta(
    model="fake-model",
    input_tokens=100,
    output_tokens=50,
    cost_usd=0.000035,
    latency_ms=12.5,
    attempts=1,
)


class FakeLLMClient:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []

    def extract_job_requirements(self, description: str) -> LLMExtraction:
        self.calls.append(description)
        if self.fail:
            raise LLMRequestError("fake failure")
        return LLMExtraction(requirements=FAKE_REQUIREMENTS, meta=FAKE_META)


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture(autouse=True)
def _isolate_dependencies(
    fake_llm: FakeLLMClient, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """No test talks to a real LLM: the client is faked, and settings carry no key,
    so a test that drops the fake gets a 503, never a network call."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    yield
    app.dependency_overrides.clear()
