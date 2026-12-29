"""Stand-ins for the Anthropic SDK client, the clock and sleep. No network, no waiting."""

from typing import Any

import anthropic
import httpx2
from anthropic.types import Message, ToolUseBlock, Usage

from app.llm import TOOL_NAME, AnthropicLLMClient

TOOL_INPUT = {
    "required_skills": ["Python", "FastAPI"],
    "nice_to_have": ["Kubernetes"],
    "years_experience": 5,
    "seniority": "senior",
    "remote_policy": "remote",
}
_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def make_message(
    content: list[Any] | None = None,
    stop_reason: str = "tool_use",
    input_tokens: int = 1_000,
    output_tokens: int = 200,
) -> Message:
    if content is None:
        content = [ToolUseBlock(id="toolu_1", type="tool_use", name=TOOL_NAME, input=TOOL_INPUT)]
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model="claude-haiku-5-5",
        content=content,
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def status_error(status: int, headers: dict[str, str] | None = None) -> anthropic.APIStatusError:
    response = httpx2.Response(status, request=_REQUEST, headers=headers)
    cls = {
        400: anthropic.BadRequestError,
        401: anthropic.AuthenticationError,
        403: anthropic.PermissionDeniedError,
        429: anthropic.RateLimitError,
    }.get(status, anthropic.InternalServerError if status >= 500 else anthropic.APIStatusError)
    return cls("SDK-INTERNAL-DETAIL", response=response, body=None)


def timeout_error() -> anthropic.APITimeoutError:
    return anthropic.APITimeoutError(request=_REQUEST)


def connection_error() -> anthropic.APIConnectionError:
    return anthropic.APIConnectionError(message="SDK-INTERNAL-DETAIL", request=_REQUEST)


class FakeClock:
    """Monotonic clock that only moves when the code under test 'sleeps'."""

    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class StubMessages:
    def __init__(self, script: list[Message | Exception]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        result = self.script.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class StubAnthropic:
    def __init__(self, script: list[Message | Exception]) -> None:
        self.messages = StubMessages(script)


def make_client(
    script: list[Message | Exception],
    model: str = "claude-haiku-5-5",
    clock: FakeClock | None = None,
) -> tuple[AnthropicLLMClient, StubAnthropic, FakeClock]:
    stub = StubAnthropic(script)
    clock = clock or FakeClock()
    client = AnthropicLLMClient(
        api_key="unused", model=model, client=stub, sleep=clock.sleep, clock=clock
    )
    return client, stub, clock
