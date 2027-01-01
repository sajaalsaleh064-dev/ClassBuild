"""Shared helper used by all three generators.

Asks Groq for JSON, retries once with a simpler prompt if the JSON is broken,
logs failures safely and prepares Pydantic schemas for Groq's strict mode.
"""

from __future__ import annotations

import copy
import logging

from pydantic import ValidationError

from classbuild.llm import InvalidJSONError

MAX_ATTEMPTS = 2  # first try + one retry
LOG_PREVIEW_CHARS = 200

# Schema keywords that are not sent to Groq. Pydantic enforces them afterwards.
_UNSENT_KEYWORDS = frozenset(
    {
        "title",
        "default",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "pattern",
        "format",
    }
)


class CourseGenerationError(Exception):
    """Base class for generation problems that are not Groq API errors."""


class ContentValidationError(CourseGenerationError):
    """The JSON was valid but broke a schema rule."""

    def __init__(self, message: str, problems: list[str] | None = None):
        super().__init__(message)
        self.problems = list(problems or [])


class StructuredGenerationError(CourseGenerationError):
    """No usable JSON even after the retry."""


def strict_schema(schema: dict) -> dict:
    """Return a cleaned copy of a Pydantic JSON schema for Groq's strict mode."""
    return _clean_schema(copy.deepcopy(schema))


def _clean_schema(node):
    """Remove unsent keywords everywhere, but never a property called 'title'."""
    if isinstance(node, list):
        return [_clean_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned = {}
    for key, value in node.items():
        if key in ("properties", "$defs") and isinstance(value, dict):
            # Keys here are property / definition names, not keywords.
            cleaned[key] = {name: _clean_schema(sub) for name, sub in value.items()}
        elif key in _UNSENT_KEYWORDS:
            continue
        else:
            cleaned[key] = _clean_schema(value)
    return cleaned


def describe_validation_error(exc: ValidationError) -> list[str]:
    """Turn a Pydantic ValidationError into short readable lines."""
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = error.get("msg", "invalid value")
        lines.append(f"{location}: {message}" if location else message)
    return lines


def request_structured_json(
    client,
    *,
    prompt: str,
    schema: dict,
    schema_name: str,
    system_prompts,
    max_completion_tokens: int,
    reasoning_effort: str,
    logger: logging.Logger,
    what: str,
    advice: str = "Please try again.",
    history=None,
):
    """Ask for JSON; retry once (with system_prompts[1]) only on InvalidJSONError.

    Any other error (auth, rate limit, network...) is raised immediately.
    When history (earlier chat turns) is given it is sent on both attempts.
    """
    model = getattr(client, "model", "unknown-model")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        system_prompt = system_prompts[min(attempt - 1, len(system_prompts) - 1)]
        kwargs = {
            "system_prompt": system_prompt,
            "max_completion_tokens": max_completion_tokens,
            "reasoning_effort": reasoning_effort,
        }
        if history is not None:
            kwargs["history"] = list(history)
        try:
            return client.generate_json(prompt, schema, schema_name, **kwargs)
        except InvalidJSONError as exc:
            _log_structured_failure(logger, model, attempt, exc)

    raise StructuredGenerationError(
        f"The AI couldn't produce a valid {what} after {MAX_ATTEMPTS} attempts. {advice}"
    )


def _log_structured_failure(logger, model, attempt, exc) -> None:
    """One warning line: model, category, attempt and a short preview only."""
    raw = getattr(exc, "failed_generation", None) or ""
    preview = " ".join(str(raw).split())[:LOG_PREVIEW_CHARS]
    logger.warning(
        "Structured output failed (model=%s, category=%s, attempt=%d/%d, finish_reason=%s): preview=%r",
        model,
        getattr(exc, "category", "unknown"),
        attempt,
        MAX_ATTEMPTS,
        getattr(exc, "finish_reason", None),
        preview,
    )
