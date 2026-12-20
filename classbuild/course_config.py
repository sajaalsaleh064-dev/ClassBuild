"""Allowed form values and validation of what the user typed.

Pure Python: no Streamlit and no AI, so it is easy to test.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

DIFFICULTY_LEVELS = ("Beginner", "Intermediate", "Advanced")
DEFAULT_DIFFICULTY = "Beginner"
MIN_LESSONS = 2
MAX_LESSONS = 5
DEFAULT_LESSONS = 3


@dataclass(frozen=True)
class CourseConfig:
    """A course configuration that has passed validation."""

    topic: str
    difficulty: str
    lesson_count: int

    def to_dict(self) -> dict:
        return asdict(self)


class CourseConfigError(ValueError):
    """Raised with the full list of problems found in the form values."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def validate_course_config(topic, difficulty, lesson_count) -> CourseConfig:
    """Validate the form values and return a clean CourseConfig."""
    errors: list[str] = []

    clean_topic = topic.strip() if isinstance(topic, str) else ""
    if not clean_topic:
        errors.append("Please enter a course topic.")

    if difficulty not in DIFFICULTY_LEVELS:
        errors.append(
            "Difficulty must be one of: " + ", ".join(DIFFICULTY_LEVELS) + "."
        )

    # bool is a subclass of int, so it must be rejected explicitly.
    if (
        not isinstance(lesson_count, int)
        or isinstance(lesson_count, bool)
        or not MIN_LESSONS <= lesson_count <= MAX_LESSONS
    ):
        errors.append(
            f"Number of lessons must be a whole number from {MIN_LESSONS} to {MAX_LESSONS}."
        )

    if errors:
        raise CourseConfigError(errors)

    return CourseConfig(
        topic=clean_topic, difficulty=difficulty, lesson_count=lesson_count
    )
