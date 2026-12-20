"""Pydantic schema for a five-question multiple-choice quiz."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from classbuild.models.course import NonEmptyStr

QUESTION_COUNT = 5
OPTION_COUNT = 4


def _normalize(text: str) -> str:
    """Collapse spaces and lower-case text, used to detect duplicates."""
    return " ".join(str(text).split()).lower()


class Question(BaseModel):
    """One question with exactly 4 options."""

    model_config = ConfigDict(extra="forbid")

    question: NonEmptyStr
    options: list[NonEmptyStr] = Field(min_length=OPTION_COUNT, max_length=OPTION_COUNT)
    correct_answer: int = Field(ge=0, le=OPTION_COUNT - 1, strict=True)
    explanation: NonEmptyStr

    @field_validator("options")
    @classmethod
    def options_must_be_distinct(cls, options):
        normalized = [_normalize(option) for option in options]
        if len(set(normalized)) != len(normalized):
            raise ValueError("options must be different from each other")
        return options


class Quiz(BaseModel):
    """The whole quiz."""

    model_config = ConfigDict(extra="forbid")

    lesson_number: int = Field(ge=1, strict=True)
    lesson_title: NonEmptyStr
    questions: list[Question] = Field(min_length=QUESTION_COUNT, max_length=QUESTION_COUNT)

    @model_validator(mode="after")
    def questions_must_be_distinct(self):
        normalized = [_normalize(q.question) for q in self.questions]
        if len(set(normalized)) != len(normalized):
            raise ValueError("questions must be different from each other")
        return self

    @model_validator(mode="after")
    def check_matches_selected_lesson(self, info: ValidationInfo):
        context = info.context or {}
        expected_number = context.get("expected_lesson_number")
        if expected_number is not None and self.lesson_number != expected_number:
            raise ValueError(
                f"expected a quiz for lesson {expected_number}, got lesson {self.lesson_number}"
            )
        expected_title = context.get("expected_title")
        if expected_title is not None and _normalize(self.lesson_title) != _normalize(expected_title):
            raise ValueError(
                f"expected lesson title '{expected_title}', got '{self.lesson_title}'"
            )
        return self


def validate_quiz(data, expected_lesson_number=None, expected_title=None) -> Quiz:
    """Validate decoded JSON against the schema and the selected lesson."""
    context = {
        "expected_lesson_number": expected_lesson_number,
        "expected_title": expected_title,
    }
    return Quiz.model_validate(data, context=context)
