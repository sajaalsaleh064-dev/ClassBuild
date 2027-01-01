"""Pydantic schemas that every AI answer must pass before it is shown."""

from classbuild.models.chat import CITATION_MARKER, ChatMessage
from classbuild.models.course import (
    CourseOutline,
    Difficulty,
    LessonOutline,
    NonEmptyStr,
    validate_outline,
)
from classbuild.models.lesson import (
    Exercise,
    LessonContent,
    LessonGrounding,
    LessonSection,
    SourceReference,
    validate_lesson,
)
from classbuild.models.quiz import (
    OPTION_COUNT,
    QUESTION_COUNT,
    Question,
    Quiz,
    validate_quiz,
)

__all__ = [
    "Difficulty",
    "NonEmptyStr",
    "LessonOutline",
    "CourseOutline",
    "validate_outline",
    "LessonSection",
    "Exercise",
    "LessonContent",
    "SourceReference",
    "LessonGrounding",
    "validate_lesson",
    "QUESTION_COUNT",
    "OPTION_COUNT",
    "Question",
    "Quiz",
    "validate_quiz",
    "ChatMessage",
    "CITATION_MARKER",
]
