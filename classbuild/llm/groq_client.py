"""A small wrapper around the official Groq SDK.

This is the only file in the project that calls Groq. It checks the API key,
sends chat requests, reads the reply and turns every SDK error into one of the
project's own error classes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import groq

from classbuild.config import get_settings
from classbuild.llm.exceptions import (
    AuthenticationError,
    EmptyResponseError,
    GroqAPIError,
    GroqConnectionError,
    GroqServerError,
    GroqTimeoutError,
    InvalidJSONError,
    MissingAPIKeyError,
    ModelNotFoundError,
    RateLimitError,
)

# Models that support strict JSON-schema output.
STRICT_SCHEMA_MODELS = frozenset({"openai/gpt-oss-20b", "openai/gpt-oss-120b"})

# Models that accept the reasoning_effort parameter.
REASONING_MODELS = frozenset({"openai/gpt-oss-20b", "openai/gpt-oss-120b"})


# ADDED (Step 10): anything that looks like a Groq API key.
_SECRET_PATTERN = re.compile(r"gsk_[A-Za-z0-9_\-]+")


def redact_secrets(text) -> str:
    """Replace anything that looks like a Groq key (gsk_...) with [redacted]."""
    if text is None:
        return ""
    return _SECRET_PATTERN.sub("[redacted]", str(text))


@dataclass(frozen=True)
class ChatText:
    """A multi-turn reply. finish_reason is "length" when the token limit cut it."""

    text: str
    finish_reason: str | None = None


class GroqClient:
    """Sends prompts to Groq and returns the result."""

    def __init__(self, api_key=None, model=None, timeout_seconds=None, max_retries=None):
        settings = get_settings()
        key = (api_key if api_key is not None else settings.groq_api_key) or ""
        key = key.strip()
        if not key:
            raise MissingAPIKeyError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq API key."
            )

        self.model = (model or settings.groq_model).strip()
        self.timeout_seconds = timeout_seconds or settings.request_timeout_seconds
        # CHANGED (Step 10): the SDK's own retries (timeouts, connection errors,
        # 408/409/429/5xx) are bounded by GROQ_MAX_RETRIES.
        self.max_retries = settings.max_retries if max_retries is None else max_retries
        # The key goes to the SDK only. It is never stored on self or printed.
        self._client = groq.Groq(
            api_key=key, timeout=self.timeout_seconds, max_retries=self.max_retries
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def generate(self, prompt: str) -> str:
        """Plain text generation: one user message in, the reply text out."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("The prompt must not be empty.")
        response = self._chat([{"role": "user", "content": prompt}])
        return self._extract_text(response)

    def chat(self, messages, max_completion_tokens=None, reasoning_effort=None) -> ChatText:
        """Multi-turn text generation from a list of {"role", "content"} messages.

        The last message must be a non-empty user message.
        """
        if not isinstance(messages, (list, tuple)) or not messages:
            raise ValueError("messages must be a non-empty list")
        for message in messages:
            if (
                not isinstance(message, dict)
                or message.get("role") not in ("system", "user", "assistant")
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError("every message needs a valid role and text content")
        last = messages[-1]
        if last["role"] != "user" or not last["content"].strip():
            raise ValueError("the last message must be a non-empty user message")

        extra = {}
        if max_completion_tokens is not None:
            extra["max_completion_tokens"] = max_completion_tokens
        if reasoning_effort is not None and self.model in REASONING_MODELS:
            extra["reasoning_effort"] = reasoning_effort

        response = self._chat([dict(m) for m in messages], **extra)
        choice = response.choices[0] if response.choices else None
        finish_reason = getattr(choice, "finish_reason", None)
        text = self._extract_text(response)
        return ChatText(text=text, finish_reason=finish_reason)

    def supports_strict_schema(self) -> bool:
        return self.model in STRICT_SCHEMA_MODELS

    def generate_json(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
        system_prompt: str | None = None,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
        history=None,
    ):
        """Structured generation. Returns decoded (still unvalidated) JSON.

        history: optional earlier chat turns, placed between the system prompt
        and the new user message.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("The prompt must not be empty.")

        system_text = system_prompt or "You are a helpful assistant that answers in JSON."
        if self.supports_strict_schema():
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            }
        else:
            response_format = {"type": "json_object"}
            system_text += (
                "\n\nRespond with a single JSON object only, no other text. "
                "It must match this JSON schema exactly:\n"
                + json.dumps(schema, indent=2)
            )

        extra = {}
        if max_completion_tokens is not None:
            extra["max_completion_tokens"] = max_completion_tokens
        if reasoning_effort is not None and self.model in REASONING_MODELS:
            extra["reasoning_effort"] = reasoning_effort

        messages = [{"role": "system", "content": system_text}]
        for turn in history or ():
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": prompt})
        response = self._chat(messages, response_format=response_format, **extra)

        choice = response.choices[0] if response.choices else None
        finish_reason = getattr(choice, "finish_reason", None)
        text = getattr(getattr(choice, "message", None), "content", None)

        if finish_reason == "length":
            raise InvalidJSONError(
                "The AI's answer was cut off because it reached the token limit.",
                category="truncated",
                finish_reason=finish_reason,
                failed_generation=text,
            )
        if not text or not text.strip():
            raise EmptyResponseError("Groq returned an empty response.")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidJSONError(
                f"The AI's answer was not valid JSON: {exc.msg}.",
                category="invalid_json",
                finish_reason=finish_reason,
                failed_generation=text,
            ) from exc

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _chat(self, messages, response_format=None, **extra):
        kwargs = {"model": self.model, "messages": messages, **extra}
        if response_format is not None:
            kwargs["response_format"] = response_format
        try:
            return self._client.chat.completions.create(**kwargs)
        # APITimeoutError is a subclass of APIConnectionError: check it first.
        except groq.APITimeoutError as exc:
            raise GroqTimeoutError(
                f"Groq did not answer within {self.timeout_seconds} seconds."
            ) from exc
        except groq.APIConnectionError as exc:
            raise GroqConnectionError(
                "Could not reach Groq. Check your internet connection."
            ) from exc
        except groq.APIStatusError as exc:
            raise self._translate_status_error(exc) from exc

    def _extract_text(self, response) -> str:
        choice = response.choices[0] if response.choices else None
        text = getattr(getattr(choice, "message", None), "content", None)
        if not text or not text.strip():
            hint = ""
            if getattr(choice, "finish_reason", None) == "length":
                hint = " The answer was cut off by the token limit."
            raise EmptyResponseError("Groq returned an empty response." + hint)
        return text.strip()

    def _translate_status_error(self, exc):
        status = getattr(exc, "status_code", None)
        detail = self._error_detail(exc)
        code = self._error_code(exc)

        if status == 400 and code == "json_validate_failed":
            failed = None
            body = self._error_body(exc)
            if isinstance(body, dict):
                failed = body.get("failed_generation")
            return InvalidJSONError(
                "The AI could not produce JSON that matches the schema.",
                category="json_validate_failed",
                failed_generation=failed,
            )
        if status in (401, 403):
            return AuthenticationError(
                "Groq rejected the API key or it may not use this model. "
                "Check GROQ_API_KEY in your .env file."
            )
        if status == 404:
            return ModelNotFoundError(
                f"The model '{self.model}' was not found. Check GROQ_MODEL in your .env file."
            )
        if status == 429:
            return RateLimitError(
                "Groq rate limit reached. Wait a minute and try again."
            )
        if status in (500, 502, 503, 504):
            return GroqServerError(
                f"Groq had a server problem (HTTP {status}). Try again later."
            )
        message = f"Groq API error (HTTP {status})"
        if detail:
            message += f": {detail}"
        return GroqAPIError(message)

    @staticmethod
    def _error_body(exc):
        body = getattr(exc, "body", None)
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            return body["error"]
        return body

    def _error_code(self, exc):
        body = self._error_body(exc)
        if isinstance(body, dict):
            return body.get("code")
        return None

    def _error_detail(self, exc):
        body = self._error_body(exc)
        if isinstance(body, dict) and body.get("message"):
            return redact_secrets(body["message"])  # CHANGED (Step 10)
        return None
