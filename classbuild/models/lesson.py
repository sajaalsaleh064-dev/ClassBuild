"""Pydantic schema for the full content of one lesson.

Stage 2: a lesson can carry the PDF passages it used, and validation checks
that every citation is genuine.
"""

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


class LessonSection(BaseModel):
    """One teaching section."""

    model_config = ConfigDict(extra="forbid")

    heading: NonEmptyStr
    explanation: NonEmptyStr
    example: NonEmptyStr  # code for programming topics, otherwise a real-world scenario
    source_ids: list[NonEmptyStr] = Field(default_factory=list)  # ADDED (Stage 2)

    @field_validator("source_ids")
    @classmethod
    def no_duplicate_ids(cls, source_ids):
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("a section must not cite the same passage twice")
        return source_ids


class Exercise(BaseModel):
    """A practical task."""

    model_config = ConfigDict(extra="forbid")

    question: NonEmptyStr
    hint: NonEmptyStr


class SourceReference(BaseModel):
    """A cited PDF passage. Filled from retrieval results, never from the AI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: NonEmptyStr
    source_filename: NonEmptyStr
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=1)
    similarity: float
    text: NonEmptyStr


class LessonGrounding(BaseModel):
    """Which PDF a grounded lesson came from and which passages it used."""

    model_config = ConfigDict(extra="forbid")

    document_fingerprint: NonEmptyStr
    source_filename: NonEmptyStr
    retrieval_query: NonEmptyStr
    sources: list[SourceReference] = Field(min_length=1)


class LessonContent(BaseModel):
    """The whole lesson."""

    model_config = ConfigDict(extra="forbid")

    lesson_number: int = Field(ge=1, strict=True)
    title: NonEmptyStr
    introduction: NonEmptyStr
    sections: list[LessonSection] = Field(min_length=2, max_length=4)
    summary: NonEmptyStr
    exercises: list[Exercise] = Field(min_length=2, max_length=2)
    grounding: LessonGrounding | None = None  # ADDED (Stage 2): None for ordinary lessons

    @property
    def is_grounded(self) -> bool:
        return self.grounding is not None

    @property
    def cited_pages(self) -> list[int]:
        if self.grounding is None:
            return []
        return sorted({source.page_number for source in self.grounding.sources})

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

    @model_validator(mode="after")
    def check_citations(self, info: ValidationInfo):
        cited = {source_id for section in self.sections for source_id in section.source_ids}

        if self.grounding is None:
            if cited:
                raise ValueError("an ordinary lesson must not contain citations")
            return self

        if not cited:
            raise ValueError("a PDF-grounded lesson must cite at least one passage")
        source_ids = [source.chunk_id for source in self.grounding.sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("each source may be listed only once")
        unknown = sorted(cited - set(source_ids))
        if unknown:
            raise ValueError(f"cited passages missing from sources: {', '.join(unknown)}")
        uncited = sorted(set(source_ids) - cited)
        if uncited:
            raise ValueError(f"sources that no section cites: {', '.join(uncited)}")

        context = info.context or {}
        expected_fingerprint = context.get("expected_fingerprint")
        if expected_fingerprint is not None and (
            self.grounding.document_fingerprint != expected_fingerprint
        ):
            raise ValueError("the sources do not come from the currently loaded PDF")

        allowed = context.get("allowed_sources")
        if allowed is not None:
            if not isinstance(allowed, dict):
                allowed = {source.chunk_id: source for source in allowed}
            for source in self.grounding.sources:
                expected = allowed.get(source.chunk_id)
                if expected is None:
                    raise ValueError(f"passage {source.chunk_id} was not retrieved")
                if isinstance(expected, dict):
                    expected = SourceReference.model_validate(expected)
                if source != expected:
                    raise ValueError(
                        f"passage {source.chunk_id} does not match the retrieved text or page"
                    )
        return self


def _normalize(text: str) -> str:
    """Collapse spaces and lower-case text so titles can be compared fairly."""
    return " ".join(str(text).split()).lower()


def validate_lesson(
    data,
    expected_lesson_number=None,
    expected_title=None,
    allowed_sources=None,
    expected_fingerprint=None,
) -> LessonContent:
    """Validate decoded JSON against the schema, the selected lesson and its sources."""
    context = {
        "expected_lesson_number": expected_lesson_number,
        "expected_title": expected_title,
        "allowed_sources": allowed_sources,
        "expected_fingerprint": expected_fingerprint,
    }
    return LessonContent.model_validate(data, context=context)
