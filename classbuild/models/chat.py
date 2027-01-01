"""Schema for one chat message.

Its validator makes it impossible to store an answer whose citations do not
match its sources.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from classbuild.models.course import NonEmptyStr
from classbuild.models.lesson import SourceReference

# Inline citation markers such as [p3-c1].
CITATION_MARKER = re.compile(r"\[(p\d+-c\d+)\]")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: NonEmptyStr
    mode: Literal["lesson", "pdf"] = "lesson"
    status: Literal["answered", "insufficient_evidence"] = "answered"
    sources: list[SourceReference] = Field(default_factory=list)
    document_fingerprint: str | None = None
    truncated: bool = False

    @property
    def cited_pages(self) -> list[int]:
        return sorted({source.page_number for source in self.sources})

    @model_validator(mode="after")
    def check_sources(self):
        is_pdf_answer = self.role == "assistant" and self.mode == "pdf"

        if not is_pdf_answer:
            if self.sources:
                raise ValueError("only PDF-mode assistant answers may have sources")
            if self.status != "answered":
                raise ValueError("only PDF-mode answers can report insufficient evidence")
            return self

        if not self.document_fingerprint:
            raise ValueError("a PDF answer must record the PDF fingerprint")

        if self.status == "insufficient_evidence":
            if self.sources:
                raise ValueError("an insufficient-evidence reply cites nothing")
            return self

        if not self.sources:
            raise ValueError("an answered PDF reply must cite at least one passage")
        ids = [source.chunk_id for source in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("each source may be listed only once")
        unknown = sorted(set(CITATION_MARKER.findall(self.content)) - set(ids))
        if unknown:
            raise ValueError(f"inline citations not in sources: {', '.join(unknown)}")
        return self
