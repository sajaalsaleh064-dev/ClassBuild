"""Session-state helpers: one embedding index for the loaded PDF, plus the last search.

Embedding every chunk is the slow step, so it happens once per PDF. Searches,
grounded lessons and PDF chat answers all call get_or_build_index(), and
afterwards only the query is embedded.
"""

from __future__ import annotations

from dataclasses import dataclass

from classbuild.rag.document_state import DOC_KEY, INDEX_KEY, SEARCH_KEY
from classbuild.rag.embeddings import EmbeddingService
from classbuild.rag.retriever import (
    DEFAULT_TOP_K,
    DocumentIndex,
    EmptyQueryError,
    NoDocumentError,
    build_index,
    search,
)


@dataclass(frozen=True)
class SearchOutcome:
    query: str
    results: list
    index_built_now: bool


def has_current_index(state, document, service) -> bool:
    index = state.get(INDEX_KEY)
    return (
        isinstance(index, DocumentIndex)
        and document is not None
        and index.document_fingerprint == document.fingerprint
        and index.chunk_ids == tuple(chunk.chunk_id for chunk in document.chunks)
        and index.model_name == service.model_name
    )


def get_or_build_index(state, document, service):
    """Return (index, built_now): the stored index, or a new one that replaces it."""
    if has_current_index(state, document, service):
        return state[INDEX_KEY], False
    state.pop(INDEX_KEY, None)
    index = build_index(document, service)
    state[INDEX_KEY] = index
    return index, True


def run_search(state, query, service=None, top_k=DEFAULT_TOP_K) -> SearchOutcome:
    """Clear old results, check inputs before any embedding work, then search."""
    state.pop(SEARCH_KEY, None)
    document = state.get(DOC_KEY)
    if document is None:
        raise NoDocumentError("Upload a PDF first.")
    if not isinstance(query, str) or not query.strip():
        raise EmptyQueryError("Please enter a question to search for.")
    query = query.strip()

    service = service or EmbeddingService()
    index, built_now = get_or_build_index(state, document, service)
    results = search(index, document, query, service, top_k)
    state[SEARCH_KEY] = {
        "fingerprint": document.fingerprint,
        "query": query,
        "results": results,
    }
    return SearchOutcome(query=query, results=results, index_built_now=built_now)


def current_results(state) -> SearchOutcome | None:
    """The last search, only if it belongs to the loaded PDF."""
    saved = state.get(SEARCH_KEY)
    document = state.get(DOC_KEY)
    if not isinstance(saved, dict) or document is None:
        return None
    if saved.get("fingerprint") != document.fingerprint:
        return None
    return SearchOutcome(query=saved["query"], results=saved["results"], index_built_now=False)
