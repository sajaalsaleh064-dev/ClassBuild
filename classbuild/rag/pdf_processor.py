"""Turn uploaded bytes into a ProcessedDocument: validate, extract, clean, chunk.

Everything happens in memory; nothing is written to disk and Groq is never called.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import unicodedata

from pypdf import PdfReader

from classbuild.rag.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_pages
from classbuild.rag.models import PageText, ProcessedDocument

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 10
_HEADER_SEARCH_BYTES = 1024


class PDFProcessingError(Exception):
    """Base class; every message is written for users."""


class InvalidFileError(PDFProcessingError):
    """Not a PDF (wrong extension or no %PDF- header)."""


class FileTooLargeError(PDFProcessingError):
    """The file is larger than MAX_FILE_SIZE_MB."""


class EmptyFileError(PDFProcessingError):
    """The uploaded file has no bytes."""


class CorruptedPDFError(PDFProcessingError):
    """The PDF cannot be read or has no pages."""


class EncryptedPDFError(PDFProcessingError):
    """The PDF needs a password."""


class NoExtractableTextError(PDFProcessingError):
    """No page has text (for example a scanned, image-only PDF)."""


def fingerprint(data: bytes) -> str:
    """SHA-256 hex digest of the file bytes: identifies a PDF by content."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_upload(filename, data) -> None:
    name = filename if isinstance(filename, str) else ""
    if not name.lower().endswith(".pdf"):
        raise InvalidFileError("Only PDF files (.pdf) are supported.")
    if not data:
        raise EmptyFileError("The uploaded file is empty.")
    if len(data) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise FileTooLargeError(f"The PDF is larger than {MAX_FILE_SIZE_MB} MB.")
    if b"%PDF-" not in bytes(data[:_HEADER_SEARCH_BYTES]):
        raise InvalidFileError("This file is not a valid PDF.")


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INLINE_SPACES = re.compile(r"[ \t\u00a0]+")
_LEADING_SPACE = re.compile(r"^[ \t\u00a0]*")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text) -> str:
    """Normalize Unicode and whitespace while keeping paragraphs and indentation."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)

    lines = []
    for line in text.split("\n"):
        indent = _LEADING_SPACE.match(line).group(0).replace("\t", "    ").replace("\u00a0", " ")
        body = _INLINE_SPACES.sub(" ", line[len(_LEADING_SPACE.match(line).group(0)):]).rstrip()
        lines.append(indent + body if body else "")
    text = "\n".join(lines)
    text = _MANY_BLANK_LINES.sub("\n\n", text)
    return text.strip("\n").rstrip()


def extract_pages(data: bytes) -> list[PageText]:
    """Open the PDF and return the cleaned text of every page."""
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise CorruptedPDFError("The PDF could not be read. It may be damaged.") from exc

    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:
            raise EncryptedPDFError(
                "This PDF is password-protected. Please upload an unprotected copy."
            ) from exc
        if not unlocked:
            raise EncryptedPDFError(
                "This PDF is password-protected. Please upload an unprotected copy."
            )

    try:
        page_list = list(reader.pages)
    except Exception as exc:
        raise CorruptedPDFError("The PDF could not be read. It may be damaged.") from exc
    if not page_list:
        raise CorruptedPDFError("The PDF has no pages.")

    pages = []
    for number, page in enumerate(page_list, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            logger.warning("Could not extract text from page %d; treating it as empty.", number)
            raw = ""
        pages.append(PageText(page_number=number, text=clean_text(raw)))
    return pages


def process_pdf(
    filename,
    data,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
) -> ProcessedDocument:
    """The full pipeline. Raises a PDFProcessingError subclass on any problem."""
    validate_pdf_upload(filename, data)
    data = bytes(data)
    pages = extract_pages(data)

    text_pages = [page for page in pages if page.text.strip()]
    if not text_pages:
        raise NoExtractableTextError(
            "No text could be extracted from this PDF. It may be a scanned or "
            "image-only document (OCR is not supported)."
        )

    chunks = chunk_pages(text_pages, filename, chunk_size, chunk_overlap)
    return ProcessedDocument(
        source_filename=filename,
        fingerprint=fingerprint(data),
        file_size_bytes=len(data),
        page_count=len(pages),
        pages_with_text=len(text_pages),
        empty_pages=[page.page_number for page in pages if not page.text.strip()],
        word_count=sum(len(page.text.split()) for page in pages),
        char_count=sum(len(page.text) for page in pages),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        pages=pages,
        chunks=chunks,
    )
