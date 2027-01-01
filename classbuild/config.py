"""Load every setting from the .env file in one place.

No other module reads environment variables directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Runs once, the first time this module is imported.
load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_RETRIES = 1  # ADDED (Step 10): SDK retries for temporary HTTP failures
MAX_ALLOWED_RETRIES = 3


@dataclass(frozen=True)
class Settings:
    """Read-only application settings."""

    groq_api_key: str
    groq_model: str
    request_timeout_seconds: int
    max_retries: int = DEFAULT_MAX_RETRIES  # ADDED (Step 10)


def get_settings() -> Settings:
    """Read the settings from the environment, falling back to safe defaults."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_MODEL

    raw_timeout = os.getenv("GROQ_TIMEOUT_SECONDS", "").strip()
    try:
        timeout = int(raw_timeout)
    except ValueError:
        timeout = DEFAULT_TIMEOUT_SECONDS
    if timeout <= 0:
        timeout = DEFAULT_TIMEOUT_SECONDS

    # ADDED (Step 10): invalid text falls back to the default; the value is clamped to 0-3.
    raw_retries = os.getenv("GROQ_MAX_RETRIES", "").strip()
    try:
        retries = int(raw_retries)
    except ValueError:
        retries = DEFAULT_MAX_RETRIES
    retries = max(0, min(MAX_ALLOWED_RETRIES, retries))

    return Settings(
        groq_api_key=api_key,
        groq_model=model,
        request_timeout_seconds=timeout,
        max_retries=retries,
    )
