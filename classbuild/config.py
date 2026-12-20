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


@dataclass(frozen=True)
class Settings:
    """Read-only application settings."""

    groq_api_key: str
    groq_model: str
    request_timeout_seconds: int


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

    return Settings(
        groq_api_key=api_key,
        groq_model=model,
        request_timeout_seconds=timeout,
    )
