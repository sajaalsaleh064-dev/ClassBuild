"""Split each page's text into overlapping passages ("chunks").

A chunk is at most chunk_size characters. Inside the second half of each window
the chunker prefers to cut at a paragraph break, then a sentence end, then a
weaker separator; if none exists it cuts at the limit. The next chunk starts
about chunk_overlap characters earlier, at a word boundary. Chunks never span
two pages, and ids encode page and position: p3-c2 is the 2nd chunk of page 3.
"""

from __future__ import annotations

from classbuild.rag.models import DocumentChunk, PageText

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150

_PARAGRAPH_BREAKS = ("\n\n",)
_SENTENCE_ENDS = (". ", "! ", "? ", ".\n", "!\n", "?\n")
_WEAK_SEPARATORS = ("\n", "; ", ": ", ", ", " ")


def _validate(chunk_size, chunk_overlap) -> None:
    for name, value in (("chunk_size", chunk_size), ("chunk_overlap", chunk_overlap)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must not be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


def _find_cut(text: str, start: int, chunk_size: int) -> int:
    """Return the end index (exclusive) of the chunk that begins at start."""
    limit = start + chunk_size
    if limit >= len(text):
        return len(text)
    earliest = start + chunk_size // 2
    for separators in (_PARAGRAPH_BREAKS, _SENTENCE_ENDS, _WEAK_SEPARATORS):
        best = -1
        for sep in separators:
            # The separator must lie completely inside the window.
            pos = text.rfind(sep, earliest, limit - len(sep) + 1)
            if pos != -1:
                # Cut after sentence punctuation; before blank space otherwise.
                end = pos + 1 if sep[0] in ".!?" else pos
                best = max(best, end)
        if best > start:
            return best
    return limit


def _next_start(text: str, start: int, cut: int, chunk_overlap: int) -> int:
    """Where the next chunk starts: about chunk_overlap earlier, on a word boundary."""
    candidate = max(cut - chunk_overlap, start + 1)
    if candidate < cut and not text[candidate - 1].isspace():
        # Move forward to the beginning of the next word, if there is one before cut.
        pos = candidate
        while pos < cut and not text[pos].isspace():
            pos += 1
        if pos < cut:
            candidate = pos
    while candidate < len(text) and text[candidate].isspace():
        candidate += 1
    return candidate


def chunk_text(text, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks. Empty text gives []; short text one chunk."""
    _validate(chunk_size, chunk_overlap)
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        cut = _find_cut(text, start, chunk_size)
        piece = text[start:cut].strip()
        if piece:
            chunks.append(piece)
        if cut >= len(text):
            break
        start = _next_start(text, start, cut, chunk_overlap)
    return chunks


def chunk_pages(
    pages,
    source_filename: str,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Chunk every page separately and return DocumentChunk objects."""
    _validate(chunk_size, chunk_overlap)
    result: list[DocumentChunk] = []
    for page in pages:
        if not isinstance(page, PageText):
            page = PageText.model_validate(page)
        for index, piece in enumerate(chunk_text(page.text, chunk_size, chunk_overlap), start=1):
            result.append(
                DocumentChunk(
                    chunk_id=f"p{page.page_number}-c{index}",
                    source_filename=source_filename,
                    page_number=page.page_number,
                    chunk_index=index,
                    text=piece,
                )
            )
    return result
