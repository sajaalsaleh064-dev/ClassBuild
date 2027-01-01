"""Keep session state consistent with the uploader.

Works on any dictionary (st.session_state included), so it is testable
without Streamlit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from classbuild.rag.models import ProcessedDocument
from classbuild.rag.pdf_processor import PDFProcessingError, fingerprint, process_pdf

logger = logging.getLogger(__name__)

DOC_KEY = "pdf_document"
DOC_STATUS_KEY = "pdf_status"
COURSE_MATERIAL_KEY = "course_material_fingerprint"
INDEX_KEY = "pdf_search_index"
SEARCH_KEY = "pdf_search_results"

GENERIC_PROCESSING_ERROR = "Something went wrong while reading this PDF. Please try another file."


@dataclass(frozen=True)
class MaterialStatus:
    document: ProcessedDocument | None
    error: str | None
    processed_now: bool


def clear_learning_material(state) -> None:
    """Remove the document and everything derived from it."""
    for key in (DOC_KEY, DOC_STATUS_KEY, INDEX_KEY, SEARCH_KEY):
        state.pop(key, None)


def sync_learning_material(state, upload, processor=None) -> MaterialStatus:
    """upload is (filename, bytes) or None.

    The same (filename, fingerprint) is processed only once; its document or
    error message is reused on reruns. A different file first clears all data
    of the previous one.
    """
    if upload is None:
        clear_learning_material(state)
        return MaterialStatus(None, None, False)

    filename, data = upload
    identity = (filename, fingerprint(bytes(data or b"")))
    status = state.get(DOC_STATUS_KEY)
    if isinstance(status, dict) and status.get("identity") == identity:
        return MaterialStatus(state.get(DOC_KEY), status.get("error"), False)

    clear_learning_material(state)
    processor = processor or process_pdf
    document, error = None, None
    try:
        document = processor(filename, data)
    except PDFProcessingError as exc:
        error = str(exc)
    except Exception:
        logger.exception("Unexpected error while processing an uploaded PDF")
        error = GENERIC_PROCESSING_ERROR

    state[DOC_STATUS_KEY] = {"identity": identity, "error": error}
    if document is not None:
        state[DOC_KEY] = document
    return MaterialStatus(document, error, True)


def attach_material_to_course(state) -> None:
    """Record which PDF (if any) was loaded when the course was generated."""
    document = state.get(DOC_KEY)
    state[COURSE_MATERIAL_KEY] = document.fingerprint if document is not None else None


def material_for_course(state) -> ProcessedDocument | None:
    """The loaded PDF, only if it is the one the current course was made with."""
    document = state.get(DOC_KEY)
    if document is not None and state.get(COURSE_MATERIAL_KEY) == document.fingerprint:
        return document
    return None
