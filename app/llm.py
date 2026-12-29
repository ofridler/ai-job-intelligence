"""LLM access behind a small protocol, so the API layer never sees SDK types or errors."""

import logging
import time
from typing import Any, Protocol

import anthropic
from anthropic.types import ToolChoiceToolParam, ToolParam, ToolUseBlock
from pydantic import ValidationError

from app.models import JobRequirements

logger = logging.getLogger("app.llm")

TIMEOUT_SECONDS = 30.0
MAX_RETRIES = 1
MAX_TOKENS = 2048
TOOL_NAME = "record_job_requirements"

SYSTEM_PROMPT = (
    "You extract hiring requirements from job postings. "
    "Use only what the posting states; do not guess. "
    "Put skills the posting calls required in required_skills and preferred or optional "
    "ones in nice_to_have. Use null for years_experience, seniority or remote_policy "
    "when the posting does not say. seniority is a short label such as junior, mid, "
    "senior, lead or principal. remote_policy is a short label such as remote, hybrid "
    "or onsite."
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
    """The LLM call failed or returned output we cannot use."""


class LLMClient(Protocol):
    def extract_job_requirements(self, description: str) -> JobRequirements: ...


class AnthropicLLMClient:
    def __init__(self, api_key: str, model: str, client: anthropic.Anthropic | None = None) -> None:
        self._model = model
        # `client` lets tests inject a stub; production builds the real SDK client.
        self._client: anthropic.Anthropic = client or anthropic.Anthropic(
            api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES
        )

    def extract_job_requirements(self, description: str) -> JobRequirements:
        tool_choice: ToolChoiceToolParam = {"type": "tool", "name": TOOL_NAME}
        start = time.perf_counter()
        # Log metadata only: never the description text, the key, or SDK messages.
        log_extra: dict[str, Any] = {"model": self._model, "description_chars": len(description)}
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=[REQUIREMENTS_TOOL],
                tool_choice=tool_choice,
                messages=[{"role": "user", "content": description}],
            )
        except anthropic.APIStatusError as exc:
            log_extra |= {"error_type": type(exc).__name__, "upstream_status": exc.status_code}
            logger.warning("llm_call_failed", extra=log_extra)
            raise LLMRequestError("LLM request failed") from None
        except anthropic.APIConnectionError as exc:  # includes APITimeoutError
            log_extra |= {"error_type": type(exc).__name__}
            logger.warning("llm_call_failed", extra=log_extra)
            raise LLMRequestError("LLM request failed") from None

        log_extra |= {
            "stop_reason": response.stop_reason,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "duration_ms": round((time.perf_counter() - start) * 1000, 2),
        }

        tool_input = next(
            (
                block.input
                for block in response.content
                if isinstance(block, ToolUseBlock) and block.name == TOOL_NAME
            ),
            None,
        )
        # refusal / max_tokens / schema_enforcement_failed: the tool input is not usable.
        if response.stop_reason != "tool_use" or tool_input is None:
            logger.warning("llm_unusable_response", extra=log_extra)
            raise LLMRequestError("LLM returned no usable result")

        try:
            requirements = JobRequirements.model_validate(tool_input)
        except ValidationError:
            logger.warning("llm_invalid_output", extra=log_extra)
            raise LLMRequestError("LLM output failed validation") from None

        logger.info("llm_call", extra=log_extra)
        return requirements
