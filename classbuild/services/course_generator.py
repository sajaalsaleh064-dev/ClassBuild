"""Turn a validated course configuration into a validated course outline."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from classbuild.course_config import CourseConfig
from classbuild.llm import GroqClient
from classbuild.models.course import CourseOutline, validate_outline
from classbuild.services.structured_output import (
    ContentValidationError,
    describe_validation_error,
    request_structured_json,
    strict_schema,
)

logger = logging.getLogger(__name__)

SCHEMA_NAME = "course_outline"
MAX_COMPLETION_TOKENS = 3000
REASONING_EFFORT = "low"

SYSTEM_PROMPT = """You are an expert instructional designer who creates clear, well-structured course outlines.

Rules:
- Stay strictly on the requested topic.
- Match the requested difficulty level exactly and set the "difficulty" field to it.
- Create exactly the requested number of lessons, numbered 1, 2, 3 ... in order.
- Order lessons from introductory to more advanced; each lesson builds on the previous one.
- Never repeat the same topic in two lessons.
- Give the course 3 to 5 practical, measurable learning objectives.
- Give every lesson a clear title, a one or two sentence description and 2 to 3 practical learning objectives.
- Do not write lesson content or quizzes yet.
- Answer with JSON only, matching the provided schema."""

RETRY_SYSTEM_PROMPT = """You create course outlines as JSON.
Return ONE valid JSON object that matches the schema exactly. No text outside the JSON.
Use exactly the requested number of lessons, numbered from 1, and the requested difficulty.
Keep every text short."""


class OutlineValidationError(ContentValidationError):
    """The JSON failed the outline schema or the user's request."""


def build_prompt(config: CourseConfig) -> str:
    """Build the user message for the outline request."""
    return (
        f"Create a course outline.\n"
        f"Topic: {config.topic}\n"
        f"Difficulty: {config.difficulty}\n"
        f"Number of lessons: exactly {config.lesson_count} lessons, "
        f"numbered 1 to {config.lesson_count}."
    )


def outline_json_schema() -> dict:
    """The CourseOutline schema, cleaned for Groq's strict mode."""
    return strict_schema(CourseOutline.model_json_schema())


class CourseGenerator:
    """The outline service."""

    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = GroqClient()
        return self._client

    def generate_outline(self, config: CourseConfig) -> CourseOutline:
        data = request_structured_json(
            self.client,
            prompt=build_prompt(config),
            schema=outline_json_schema(),
            schema_name=SCHEMA_NAME,
            system_prompts=(SYSTEM_PROMPT, RETRY_SYSTEM_PROMPT),
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort=REASONING_EFFORT,
            logger=logger,
            what="course outline",
            advice="Please try again, or try a simpler topic or fewer lessons.",
        )
        try:
            return validate_outline(
                data,
                expected_lesson_count=config.lesson_count,
                expected_difficulty=config.difficulty,
            )
        except ValidationError as exc:
            problems = describe_validation_error(exc)
            logger.warning("Course outline failed validation: %s", "; ".join(problems))
            raise OutlineValidationError(
                "The AI's course outline did not match your request. Please try again.",
                problems,
            ) from exc
