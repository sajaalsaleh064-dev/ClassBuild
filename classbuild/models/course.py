"""Pydantic schema for a course outline."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

Difficulty = Literal["Beginner", "Intermediate", "Advanced"]
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class LessonOutline(BaseModel):
    """One lesson in the outline (no full content yet)."""

    model_config = ConfigDict(extra="forbid")

    lesson_number: int = Field(ge=1, strict=True)
    title: NonEmptyStr
    description: NonEmptyStr
    learning_objectives: list[NonEmptyStr] = Field(min_length=2, max_length=3)


class CourseOutline(BaseModel):
    """The whole course outline."""

    model_config = ConfigDict(extra="forbid")

    title: NonEmptyStr
    description: NonEmptyStr
    difficulty: Difficulty
    learning_objectives: list[NonEmptyStr] = Field(min_length=3, max_length=5)
    lessons: list[LessonOutline] = Field(min_length=1)

    @model_validator(mode="after")
    def check_lesson_numbers(self):
        numbers = [lesson.lesson_number for lesson in self.lessons]
        expected = list(range(1, len(self.lessons) + 1))
        if numbers != expected:
            raise ValueError(
                f"lesson numbers must be {expected} in order, got {numbers}"
            )
        return self

    @model_validator(mode="after")
    def check_unique_lesson_titles(self):
        """ADDED (Step 10 audit): no repeated lesson title, ignoring case and spacing."""
        seen = {}
        for lesson in self.lessons:
            key = " ".join(lesson.title.split()).casefold()
            if key in seen:
                raise ValueError(
                    f"Lesson titles must be different: lessons {seen[key]} and "
                    f"{lesson.lesson_number} are both called '{lesson.title}'"
                )
            seen[key] = lesson.lesson_number
        return self

    @model_validator(mode="after")
    def check_matches_request(self, info: ValidationInfo):
        context = info.context or {}
        expected_count = context.get("expected_lesson_count")
        if expected_count is not None and len(self.lessons) != expected_count:
            raise ValueError(
                f"expected exactly {expected_count} lessons, got {len(self.lessons)}"
            )
        expected_difficulty = context.get("expected_difficulty")
        if expected_difficulty is not None and self.difficulty != expected_difficulty:
            raise ValueError(
                f"expected difficulty {expected_difficulty}, got {self.difficulty}"
            )
        return self


def validate_outline(data, expected_lesson_count=None, expected_difficulty=None) -> CourseOutline:
    """Validate decoded JSON. Raises pydantic.ValidationError on any problem."""
    context = {
        "expected_lesson_count": expected_lesson_count,
        "expected_difficulty": expected_difficulty,
    }
    return CourseOutline.model_validate(data, context=context)
