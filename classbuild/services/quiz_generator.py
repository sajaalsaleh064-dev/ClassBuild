"""Generate a 5-question quiz from the lesson's full generated content."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from classbuild.llm import GroqClient
from classbuild.models.course import CourseOutline, LessonOutline
from classbuild.models.lesson import LessonContent
from classbuild.models.quiz import OPTION_COUNT, QUESTION_COUNT, Quiz, validate_quiz
from classbuild.services.lesson_generator import LessonSelectionError, find_lesson
from classbuild.services.structured_output import (
    ContentValidationError,
    CourseGenerationError,
    describe_validation_error,
    request_structured_json,
    strict_schema,
)

logger = logging.getLogger(__name__)

SCHEMA_NAME = "lesson_quiz"
MAX_COMPLETION_TOKENS = 3000
REASONING_EFFORT = "low"

SYSTEM_PROMPT = f"""You are an experienced teacher who writes fair multiple-choice quizzes.

Rules:
- Write exactly {QUESTION_COUNT} different questions about the lesson you are given.
- Every question has exactly {OPTION_COUNT} distinct options.
- Exactly one option is correct; correct_answer is its index from 0 to {OPTION_COUNT - 1}.
- Every question has a short explanation of why the correct answer is right.
- Use only concepts taught in the lesson content.
- Mix understanding questions and application questions.
- No trick questions, no "all of the above" or "none of the above".
- Use exactly the lesson number and lesson title you are given.
- Answer with JSON only, matching the provided schema."""

RETRY_SYSTEM_PROMPT = f"""You write a quiz as JSON.
Return ONE valid JSON object that matches the schema exactly. No text outside the JSON.
Exactly {QUESTION_COUNT} questions, {OPTION_COUNT} distinct options each, correct_answer from 0 to {OPTION_COUNT - 1}.
Keep every text short."""


class QuizPrerequisiteError(CourseGenerationError):
    """The lesson content needed for the quiz is missing or belongs to another lesson."""


class QuizValidationError(ContentValidationError):
    """The JSON failed the quiz schema or doesn't match the lesson."""


def build_quiz_prompt(outline: CourseOutline, lesson: LessonOutline, content: LessonContent) -> str:
    """Build the user message from the course, the lesson and its full text."""
    objectives = "\n".join(f"- {o}" for o in lesson.learning_objectives)
    sections = "\n\n".join(
        f"Section: {section.heading}\n{section.explanation}\nExample:\n{section.example}"
        for section in content.sections
    )
    return (
        f"Course title: {outline.title}\n"
        f"Difficulty: {outline.difficulty}\n\n"
        f"Write a quiz for Lesson {lesson.lesson_number}: {lesson.title}\n"
        f"Lesson objectives:\n{objectives}\n\n"
        f"--- LESSON CONTENT ---\n"
        f"Introduction:\n{content.introduction}\n\n"
        f"{sections}\n\n"
        f"Summary:\n{content.summary}\n"
        f"--- END OF LESSON CONTENT ---\n\n"
        f'Use exactly lesson_number {lesson.lesson_number} and lesson_title "{lesson.title}".'
    )


def quiz_json_schema(lesson: LessonOutline) -> dict:
    """Quiz schema with the lesson pinned and correct_answer limited to 0-3."""
    schema = strict_schema(Quiz.model_json_schema())
    schema["properties"]["lesson_number"] = {
        "type": "integer",
        "enum": [lesson.lesson_number],
    }
    schema["properties"]["lesson_title"] = {"type": "string", "enum": [lesson.title]}
    schema["$defs"]["Question"]["properties"]["correct_answer"] = {
        "type": "integer",
        "enum": list(range(OPTION_COUNT)),
    }
    return schema


class QuizGenerator:
    """The quiz service."""

    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = GroqClient()
        return self._client

    def generate_quiz(self, outline: CourseOutline, lesson_number, content: LessonContent) -> Quiz:
        try:
            lesson = find_lesson(outline, lesson_number)
        except LessonSelectionError as exc:
            raise QuizPrerequisiteError(str(exc)) from exc
        if content is None:
            raise QuizPrerequisiteError(
                "Generate the lesson content before creating its quiz."
            )
        if content.lesson_number != lesson.lesson_number:
            raise QuizPrerequisiteError(
                f"The lesson content belongs to lesson {content.lesson_number}, "
                f"not lesson {lesson.lesson_number}."
            )

        data = request_structured_json(
            self.client,
            prompt=build_quiz_prompt(outline, lesson, content),
            schema=quiz_json_schema(lesson),
            schema_name=SCHEMA_NAME,
            system_prompts=(SYSTEM_PROMPT, RETRY_SYSTEM_PROMPT),
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort=REASONING_EFFORT,
            logger=logger,
            what="quiz",
            advice="Please try again.",
        )
        try:
            return validate_quiz(
                data,
                expected_lesson_number=lesson.lesson_number,
                expected_title=lesson.title,
            )
        except ValidationError as exc:
            problems = describe_validation_error(exc)
            logger.warning("Quiz failed validation: %s", "; ".join(problems))
            raise QuizValidationError(
                "The AI's quiz did not pass the quality checks. Please try again.",
                problems,
            ) from exc
