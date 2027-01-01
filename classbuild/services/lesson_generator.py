"""Generate the full content of ONE lesson, using the whole outline as context."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from classbuild.llm import GroqClient
from classbuild.models.course import CourseOutline, LessonOutline
from classbuild.models.lesson import LessonContent, validate_lesson
from classbuild.services.structured_output import (
    ContentValidationError,
    CourseGenerationError,
    describe_validation_error,
    request_structured_json,
    strict_schema,
)

logger = logging.getLogger(__name__)

SCHEMA_NAME = "lesson_content"
MAX_COMPLETION_TOKENS = 4000  # lessons are longer than outlines
REASONING_EFFORT = "low"

SYSTEM_PROMPT = """You are an experienced teacher who writes clear, practical lessons.

Rules:
- Write the content of ONE lesson only: the lesson you are given.
- Use exactly the lesson number and title you are given.
- Match the course difficulty level.
- Start with a short introduction.
- Write 2 to 4 sections. Each section has a heading, a clear explanation and an example.
- For programming topics the example is a short code snippet; otherwise it is a real-world scenario.
- Do not repeat topics that belong to the other lessons of the course.
- End with a short summary and exactly 2 practical exercises, each with a helpful hint.
- Keep the whole lesson around 400 to 700 words.
- Do not write a quiz.
- Answer with JSON only, matching the provided schema."""

RETRY_SYSTEM_PROMPT = """You write one lesson as JSON.
Return ONE valid JSON object that matches the schema exactly. No text outside the JSON.
Use the given lesson number and title. 2 to 4 sections, exactly 2 exercises.
Keep every text short."""


class LessonSelectionError(CourseGenerationError):
    """There is no outline, or the chosen lesson number isn't in it."""


class LessonValidationError(ContentValidationError):
    """The JSON failed the lesson schema or doesn't match the selected lesson."""


def find_lesson(outline: CourseOutline | None, lesson_number) -> LessonOutline:
    """Return that lesson from the outline, or raise LessonSelectionError."""
    if outline is None:
        raise LessonSelectionError("Generate a course outline first.")
    for lesson in outline.lessons:
        if lesson.lesson_number == lesson_number:
            return lesson
    available = ", ".join(str(lesson.lesson_number) for lesson in outline.lessons)
    raise LessonSelectionError(
        f"Lesson {lesson_number} is not in this course. Available lessons: {available}."
    )


def build_lesson_prompt(outline: CourseOutline, lesson: LessonOutline) -> str:
    """Build the user message for one lesson."""
    course_objectives = "\n".join(f"- {o}" for o in outline.learning_objectives)
    lesson_objectives = "\n".join(f"- {o}" for o in lesson.learning_objectives)
    other_lessons = "\n".join(
        f"- Lesson {other.lesson_number}: {other.title}"
        for other in outline.lessons
        if other.lesson_number != lesson.lesson_number
    ) or "- (none)"
    return (
        f"Course title: {outline.title}\n"
        f"Difficulty: {outline.difficulty}\n"
        f"Course objectives:\n{course_objectives}\n\n"
        f"Write the full content of this lesson:\n"
        f"Lesson {lesson.lesson_number}: {lesson.title}\n"
        f"Description: {lesson.description}\n"
        f"Lesson objectives:\n{lesson_objectives}\n\n"
        f"Other lessons in the course (do not repeat their topics):\n{other_lessons}\n\n"
        f'Use exactly lesson_number {lesson.lesson_number} and title "{lesson.title}".'
    )


def _without_source_fields(schema: dict) -> dict:
    """Remove grounding and source_ids (and their definitions) from the schema.

    Ordinary lessons must never contain citations.
    """
    schema["properties"].pop("grounding", None)
    schema["required"] = [name for name in schema.get("required", []) if name != "grounding"]
    defs = schema.get("$defs", {})
    section = defs.get("LessonSection")
    if section is not None:
        section["properties"].pop("source_ids", None)
        section["required"] = [n for n in section.get("required", []) if n != "source_ids"]
    defs.pop("LessonGrounding", None)
    defs.pop("SourceReference", None)
    return schema


def lesson_json_schema(lesson: LessonOutline) -> dict:
    """LessonContent schema with lesson_number and title pinned to the selected lesson."""
    schema = _without_source_fields(strict_schema(LessonContent.model_json_schema()))
    schema["properties"]["lesson_number"] = {
        "type": "integer",
        "enum": [lesson.lesson_number],
    }
    schema["properties"]["title"] = {"type": "string", "enum": [lesson.title]}
    return schema


class LessonGenerator:
    """The lesson service."""

    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = GroqClient()
        return self._client

    def generate_lesson(self, outline: CourseOutline, lesson_number) -> LessonContent:
        lesson = find_lesson(outline, lesson_number)
        data = request_structured_json(
            self.client,
            prompt=build_lesson_prompt(outline, lesson),
            schema=lesson_json_schema(lesson),
            schema_name=SCHEMA_NAME,
            system_prompts=(SYSTEM_PROMPT, RETRY_SYSTEM_PROMPT),
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort=REASONING_EFFORT,
            logger=logger,
            what="lesson",
            advice="Please try again.",
        )
        try:
            return validate_lesson(
                data,
                expected_lesson_number=lesson.lesson_number,
                expected_title=lesson.title,
            )
        except ValidationError as exc:
            problems = describe_validation_error(exc)
            logger.warning("Lesson failed validation: %s", "; ".join(problems))
            raise LessonValidationError(
                "The AI's lesson did not match the selected lesson. Please try again.",
                problems,
            ) from exc
