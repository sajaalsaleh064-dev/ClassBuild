"""Pydantic schema for the full content of one lesson."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from classbuild.models.course import NonEmptyStr


class LessonSection(BaseModel):
    """One teaching section."""

    model_config = ConfigDict(extra="forbid")

    heading: NonEmptyStr
    explanation: NonEmptyStr
    example: NonEmptyStr  # code for programming topics, otherwise a real-world scenario


class Exercise(BaseModel):
    """A practical task."""

    model_config = ConfigDict(extra="forbid")

    question: NonEmptyStr
    hint: NonEmptyStr


class LessonContent(BaseModel):
    """The whole lesson."""

    model_config = ConfigDict(extra="forbid")

    lesson_number: int = Field(ge=1, strict=True)
    title: NonEmptyStr
    introduction: NonEmptyStr
    sections: list[LessonSection] = Field(min_length=2, max_length=4)
    summary: NonEmptyStr
    exercises: list[Exercise] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def check_matches_selected_lesson(self, info: ValidationInfo):
        context = info.context or {}
        expected_number = context.get("expected_lesson_number")
        if expected_number is not None and self.lesson_number != expected_number:
            raise ValueError(
                f"expected lesson {expected_number}, got lesson {self.lesson_number}"
            )
        expected_title = context.get("expected_title")
        if expected_title is not None and _normalize(self.title) != _normalize(expected_title):
            raise ValueError(
                f"expected title '{expected_title}', got '{self.title}'"
            )
        return self


def _normalize(text: str) -> str:
    """Collapse spaces and lower-case text so titles can be compared fairly."""
    return " ".join(str(text).split()).lower()


def validate_lesson(data, expected_lesson_number=None, expected_title=None) -> LessonContent:
    """Validate decoded JSON against the schema and the selected lesson."""
    context = {
        "expected_lesson_number": expected_lesson_number,
        "expected_title": expected_title,
    }
    return LessonContent.model_validate(data, context=context)
