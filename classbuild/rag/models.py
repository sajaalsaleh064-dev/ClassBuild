"""Pydantic models for processed PDF data."""

from __future__ import annotations

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    model_validator,
)

_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]


class PageText(BaseModel):
    """The cleaned text of one page (empty for image-only pages)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int = Field(ge=1)
    text: str = ""


class DocumentChunk(BaseModel):
    """One passage of a page. chunk_id encodes page and position, e.g. p3-c2."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: _NonEmptyStr
    source_filename: _NonEmptyStr
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=1)
    text: _NonEmptyStr

    @property
    def char_count(self) -> int:
        return len(self.text)


class ProcessedDocument(BaseModel):
    """An uploaded PDF after validation, extraction, cleaning and chunking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_filename: _NonEmptyStr
    fingerprint: _NonEmptyStr
    file_size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=1)
    pages_with_text: int = Field(ge=0)
    empty_pages: list[int] = Field(default_factory=list)
    word_count: int = Field(ge=0)
    char_count: int = Field(ge=0)
    chunk_size: int = Field(ge=1)
    chunk_overlap: int = Field(ge=0)
    pages: list[PageText] = Field(default_factory=list)
    chunks: list[DocumentChunk] = Field(default_factory=list)

    @computed_field
    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @model_validator(mode="after")
    def check_consistency(self):
        if self.pages_with_text + len(self.empty_pages) != self.page_count:
            raise ValueError("page counts do not add up")
        ids = [chunk.chunk_id for chunk in self.chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("chunk ids must be unique")
        return self

    def get_chunk(self, chunk_id: str) -> DocumentChunk | None:
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None
