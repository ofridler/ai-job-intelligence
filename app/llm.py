"""LLM access behind a small protocol, so the API layer never sees SDK types or errors."""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, NoReturn, Protocol

import anthropic
from anthropic.types import (
    Message,
    MessageParam,
    OutputConfigParam,
    TextBlock,
    ToolChoiceParam,
    ToolParam,
    ToolUseBlock,
)
from pydantic import ValidationError

from app.models import JobRequirements, LLMCallMeta

logger = logging.getLogger("app.llm")

# Retry policy. We run our own loop instead of the SDK's built-in retries
# (max_retries=0 on the SDK client) because the SDK's cannot express this policy:
# it also retries 408/409 and x-should-retry responses, has no total time budget,
# does not report the attempt count, and its sleep cannot be injected for tests.
MAX_ATTEMPTS = 3
TOTAL_BUDGET_S = 60.0
PER_ATTEMPT_TIMEOUT_S = 30.0
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 8.0
TOOL_NAME = "record_job_requirements"

SYSTEM_PROMPT = (
    "You extract hiring requirements from job postings. "
    "Use only what the posting states; do not guess. "
    "Put skills the posting calls required in required_skills and preferred or optional "
    "ones in nice_to_have. Use null for years_experience, seniority or remote_policy "
    "when the posting does not say. seniority is a short label such as junior, mid, "
    "senior, lead or principal. remote_policy is a short label such as remote, hybrid "
    "or onsite.\n\n"
    "Skill rules for required_skills and nice_to_have:\n"
    "- One skill per item, a bare name with no qualifiers or explanations: "
    "'PostgreSQL', not 'PostgreSQL in production'.\n"
    "- Alternatives become separate items: 'Go or Python' becomes 'Go' and 'Python'.\n"
    "- Write skill names in English with their canonical spelling, such as PostgreSQL, "
    "Kubernetes, CI/CD. Translate requirement phrases in other languages, such as "
    "Hebrew, to short English skill names: 'ניסיון בעבודה עם דוקר' becomes 'Docker'.\n"
    "- Leave out generic filler that is not a specific skill, such as 'backend "
    "development', 'teamwork' or 'passion for technology'."
)
# Only sent when the tool call is not forced (see RequestConfig).
CALL_TOOL_INSTRUCTION = (
    f" Always answer by calling the {TOOL_NAME} tool exactly once; do not reply in text."
)

# Hand-written rather than JobRequirements.model_json_schema(), which adds titles
# and defaults; strict tool use wants a plain schema. tests/test_llm.py checks that
# its properties match the model's fields.
REQUIREMENTS_TOOL: ToolParam = {
    "name": TOOL_NAME,
    "description": "Record the requirements extracted from a job posting.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "required_skills": {"type": "array", "items": {"type": "string"}},
            "nice_to_have": {"type": "array", "items": {"type": "string"}},
            "years_experience": {"type": ["integer", "null"]},
            "seniority": {"type": ["string", "null"]},
            "remote_policy": {"type": ["string", "null"]},
        },
        "required": [
            "required_skills",
            "nice_to_have",
            "years_experience",
            "seniority",
            "remote_policy",
        ],
        "additionalProperties": False,
    },
}


class LLMError(Exception):
    """Base class for every error the LLM layer raises to the API layer."""


class LLMNotConfiguredError(LLMError):
    """No API key is configured."""


class LLMRequestError(LLMError):
    """The LLM call failed, retries were exhausted, or the output is unusable."""


@dataclass(frozen=True)
class ModelPricing:
    """USD per million tokens. Optional long-prompt rates apply above the threshold."""

    input_per_mtok: float
    output_per_mtok: float
    long_prompt_threshold: int | None = None
    long_input_per_mtok: float | None = None
    long_output_per_mtok: float | None = None


PRICING: dict[str, ModelPricing] = {
    # Haiku 5.5 bills prompts over 100K input tokens at a higher rate.
    "claude-haiku-5-5": ModelPricing(0.10, 0.50, 100_000, 0.50, 2.50),
    "claude-sonnet-5-6": ModelPricing(2.00, 10.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    pricing = PRICING.get(model)
    if pricing is None:
        return None
    input_rate, output_rate = pricing.input_per_mtok, pricing.output_per_mtok
    if (
        pricing.long_prompt_threshold is not None
        and input_tokens > pricing.long_prompt_threshold
        and pricing.long_input_per_mtok is not None
        and pricing.long_output_per_mtok is not None
    ):
        input_rate, output_rate = pricing.long_input_per_mtok, pricing.long_output_per_mtok
    return round((input_tokens * input_rate + output_tokens * output_rate) / 1_000_000, 6)


@dataclass(frozen=True)
class RequestConfig:
    """How to ask a given model for the tool call.

    Claude Haiku 5.5 accepts a forced tool_choice (and then skips thinking). Claude
    Sonnet 5.6, and the other 5.5+ Sonnet/Opus models, reject a forced tool_choice
    with a 400 and always think, so they get tool_choice=auto plus a prompt
    instruction, a low effort, and room in max_tokens for the thinking.
    """

    force_tool: bool
    max_tokens: int
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None


REQUEST_CONFIGS: dict[str, RequestConfig] = {
    "claude-haiku-5-5": RequestConfig(force_tool=True, max_tokens=2048),
}
# Unknown models get the safe option: most current models reject a forced tool_choice.
DEFAULT_REQUEST_CONFIG = RequestConfig(force_tool=False, max_tokens=8000, effort="low")


def request_config(model: str) -> RequestConfig:
    return REQUEST_CONFIGS.get(model, DEFAULT_REQUEST_CONFIG)


@dataclass(frozen=True)
class LLMExtraction:
    requirements: JobRequirements
    meta: LLMCallMeta


class LLMClient(Protocol):
    def extract_job_requirements(self, description: str) -> LLMExtraction: ...


# Agent turns: room for thinking plus the answer, on every model.
AGENT_MAX_TOKENS = 8000
AGENT_EFFORT: Literal["medium"] = "medium"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class AgentTurn:
    """Either tool calls to run, or (when there are none) the final answer as JSON text."""

    tool_calls: list[ToolCall]
    text: str
    content: Any  # the raw reply; send it back unchanged, it can hold thinking blocks
    meta: LLMCallMeta


class AgentLLM(Protocol):
    def next_turn(
        self,
        system: str,
        messages: list[MessageParam],
        tools: list[ToolParam],
        answer_schema: dict[str, Any],
    ) -> AgentTurn: ...


def _is_transient(exc: anthropic.APIError) -> bool:
    if isinstance(exc, anthropic.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


def _retry_after_s(exc: anthropic.APIError) -> float | None:
    if not isinstance(exc, anthropic.APIStatusError):
        return None
    value = exc.response.headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:  # HTTP-date form: fall back to our own backoff
        return None


class AnthropicLLMClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        client: anthropic.Anthropic | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self._model = model
        # `client`, `sleep`, `clock` and `rng` are injectable for tests.
        self._client: anthropic.Anthropic = client or anthropic.Anthropic(
            api_key=api_key, timeout=PER_ATTEMPT_TIMEOUT_S, max_retries=0
        )
        self._sleep = sleep
        self._clock = clock
        self._rng = rng or random.Random()

    def _backoff_s(self, attempt: int, exc: anthropic.APIError) -> float:
        retry_after = _retry_after_s(exc)
        if retry_after is not None:
            return retry_after
        # Full jitter: uniform in [0, min(cap, base * 2^(attempt-1))].
        return self._rng.uniform(0, min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** (attempt - 1)))

    def _fail(
        self,
        log_extra: dict[str, Any],
        attempts: int,
        error_type: str,
        latency_ms: float,
        status: int | None = None,
    ) -> NoReturn:
        log_extra.update(
            attempts=attempts,
            last_error_type=error_type,
            last_status=status,
            latency_ms=latency_ms,
        )
        logger.warning("llm_call_failed", extra=log_extra)
        raise LLMRequestError("LLM request failed") from None

    def _send(
        self, create: Callable[[float], Message], log_extra: dict[str, Any]
    ) -> tuple[Message, LLMCallMeta]:
        """Run `create(timeout)` under the retry policy. Adds usage and cost to `log_extra`;
        the caller logs the outcome once it knows whether the output is usable."""
        start = self._clock()
        deadline = start + TOTAL_BUDGET_S

        def elapsed_ms() -> float:
            return round((self._clock() - start) * 1000, 2)

        attempt = 0
        while True:
            attempt += 1
            remaining = deadline - self._clock()
            if remaining <= 0:
                self._fail(log_extra, attempt - 1, "BudgetExhausted", elapsed_ms())
            try:
                response = create(min(PER_ATTEMPT_TIMEOUT_S, remaining))
                break
            except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
                error_type = type(exc).__name__
                status = exc.status_code if isinstance(exc, anthropic.APIStatusError) else None
                if not _is_transient(exc) or attempt >= MAX_ATTEMPTS:
                    self._fail(log_extra, attempt, error_type, elapsed_ms(), status)
                delay = self._backoff_s(attempt, exc)
                if self._clock() + delay >= deadline:
                    self._fail(log_extra, attempt, error_type, elapsed_ms(), status)
                logger.info(
                    "llm_retry",
                    extra={
                        "model": self._model,
                        "attempt": attempt,
                        "error_type": error_type,
                        "status": status,
                        "backoff_s": round(delay, 3),
                    },
                )
                self._sleep(delay)

        usage = response.usage
        meta = LLMCallMeta(
            model=self._model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=cost_usd(self._model, usage.input_tokens, usage.output_tokens),
            latency_ms=elapsed_ms(),
            attempts=attempt,
        )
        if meta.cost_usd is None:
            logger.warning("llm_model_not_priced", extra={"model": self._model})
        # The call is billed even if its output is unusable, so cost goes on every line.
        log_extra |= meta.model_dump() | {"stop_reason": response.stop_reason}
        return response, meta

    def extract_job_requirements(self, description: str) -> LLMExtraction:
        config = request_config(self._model)
        tool_choice: ToolChoiceParam
        system = SYSTEM_PROMPT
        if config.force_tool:
            tool_choice = {"type": "tool", "name": TOOL_NAME}
        else:
            tool_choice = {"type": "auto"}
            system += CALL_TOOL_INSTRUCTION
        output_config: OutputConfigParam | anthropic.Omit = (
            {"effort": config.effort} if config.effort else anthropic.omit
        )
        # Log metadata only: never the description text, the key, or SDK messages.
        log_extra: dict[str, Any] = {"model": self._model, "description_chars": len(description)}
        response, meta = self._send(
            lambda timeout: self._client.messages.create(
                model=self._model,
                max_tokens=config.max_tokens,
                system=system,
                tools=[REQUIREMENTS_TOOL],
                tool_choice=tool_choice,
                output_config=output_config,
                messages=[{"role": "user", "content": description}],
                timeout=timeout,
            ),
            log_extra,
        )

        tool_input = next(
            (
                block.input
                for block in response.content
                if isinstance(block, ToolUseBlock) and block.name == TOOL_NAME
            ),
            None,
        )
        # refusal / max_tokens / schema_enforcement_failed: not transient, not retried.
        if response.stop_reason != "tool_use" or tool_input is None:
            error_type = f"UnusableResponse:{response.stop_reason}"
            self._fail(log_extra, meta.attempts, error_type, meta.latency_ms)
        try:
            requirements = JobRequirements.model_validate(tool_input)
        except ValidationError:
            self._fail(log_extra, meta.attempts, "InvalidToolOutput", meta.latency_ms)

        logger.info("llm_call", extra=log_extra)
        return LLMExtraction(requirements=requirements, meta=meta)

    def next_turn(
        self,
        system: str,
        messages: list[MessageParam],
        tools: list[ToolParam],
        answer_schema: dict[str, Any],
    ) -> AgentTurn:
        # Log metadata only: messages hold the candidate's profile.
        log_extra: dict[str, Any] = {"model": self._model, "messages": len(messages)}
        response, meta = self._send(
            lambda timeout: self._client.messages.create(
                model=self._model,
                max_tokens=AGENT_MAX_TOKENS,
                system=system,
                tools=tools,
                tool_choice={"type": "auto"},
                output_config={
                    "effort": AGENT_EFFORT,
                    "format": {"type": "json_schema", "schema": answer_schema},
                },
                messages=messages,
                timeout=timeout,
            ),
            log_extra,
        )

        calls = [
            ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
            for block in response.content
            if isinstance(block, ToolUseBlock)
        ]
        texts = [block.text for block in response.content if isinstance(block, TextBlock)]
        # Any other stop reason can carry a cut-off tool call or answer, so use neither.
        usable = (response.stop_reason == "tool_use" and calls) or (
            response.stop_reason == "end_turn" and texts and not calls
        )
        if not usable:
            error_type = f"UnusableResponse:{response.stop_reason}"
            self._fail(log_extra, meta.attempts, error_type, meta.latency_ms)
        logger.info("llm_call", extra=log_extra)
        return AgentTurn(
            tool_calls=calls,
            text=texts[-1] if texts else "",
            content=response.content,
            meta=meta,
        )
