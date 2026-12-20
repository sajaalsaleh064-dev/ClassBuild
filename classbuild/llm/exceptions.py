"""One error class per kind of failure, all inheriting from GroqClientError."""

from __future__ import annotations


class GroqClientError(Exception):
    """Base class of every error raised by the Groq client."""


class MissingAPIKeyError(GroqClientError):
    """GROQ_API_KEY is not set."""


class AuthenticationError(GroqClientError):
    """The key is invalid, revoked or not allowed to use the model (401/403)."""


class ModelNotFoundError(GroqClientError):
    """The model in GROQ_MODEL does not exist (404)."""


class RateLimitError(GroqClientError):
    """Too many requests or tokens in a time window (429)."""


class GroqTimeoutError(GroqClientError):
    """The request took longer than GROQ_TIMEOUT_SECONDS."""


class GroqConnectionError(GroqClientError):
    """Groq could not be reached (no internet, DNS or proxy problem)."""


class GroqServerError(GroqClientError):
    """A problem on Groq's side (500, 502, 503, 504)."""


class EmptyResponseError(GroqClientError):
    """Groq answered but the answer had no text."""


class InvalidJSONError(GroqClientError):
    """JSON generation failed.

    category is one of "json_validate_failed", "truncated" or "invalid_json".
    failed_generation holds the raw text and is only used in logs.
    """

    def __init__(
        self,
        message: str,
        *,
        category: str = "invalid_json",
        finish_reason: str | None = None,
        failed_generation: str | None = None,
    ):
        super().__init__(message)
        self.category = category
        self.finish_reason = finish_reason
        self.failed_generation = failed_generation


class GroqAPIError(GroqClientError):
    """Any other API error not covered above."""
