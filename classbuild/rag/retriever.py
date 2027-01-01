"""Semantic search: rank a document's chunks by cosine similarity to a query.

cos(q, m) = (m . q) / (|m| * |q|): 1 means the same direction, 0 unrelated,
-1 opposite. No relevance threshold is applied here; the services decide
what counts as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from classbuild.rag.models import ProcessedDocument

DEFAULT_TOP_K = 3


class RetrievalError(Exception):
    """Base class; every message is written for users."""


class EmptyQueryError(RetrievalError):
    """The query is empty."""


class NoDocumentError(RetrievalError):
    """No PDF is loaded (or it has no passages)."""


class IndexMismatchError(RetrievalError):
    """The search index belongs to another document."""


@dataclass(frozen=True)
class DocumentIndex:
    """Ties an embedding matrix to one document."""

    document_fingerprint: str
    model_name: str
    chunk_ids: tuple
    embeddings: np.ndarray

    def __post_init__(self):
        matrix = np.array(self.embeddings, dtype=np.float32, copy=True)
        matrix.setflags(write=False)
        object.__setattr__(self, "embeddings", matrix)
        object.__setattr__(self, "chunk_ids", tuple(self.chunk_ids))
        if matrix.ndim != 2 or matrix.shape[0] != len(self.chunk_ids):
            raise ValueError("one embedding row is needed per chunk id")

    @property
    def size(self) -> int:
        return len(self.chunk_ids)


@dataclass(frozen=True)
class SearchResult:
    rank: int
    chunk_id: str
    source_filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float


def cosine_similarity(query, matrix) -> np.ndarray:
    """Similarity of one vector against every row; zero vectors score 0."""
    q = np.asarray(query, dtype=np.float64).reshape(-1)
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] != q.shape[0]:
        raise ValueError("query and matrix dimensions do not match")
    denominators = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
    dots = m @ q
    scores = np.zeros(m.shape[0], dtype=np.float64)
    valid = (denominators > 0) & np.isfinite(denominators) & np.isfinite(dots)
    scores[valid] = dots[valid] / denominators[valid]
    return np.clip(scores, -1.0, 1.0)


def build_index(document: ProcessedDocument, service) -> DocumentIndex:
    """Embed all chunks in one batched call."""
    if document is None or not document.chunks:
        raise NoDocumentError("Upload a PDF with text first.")
    embeddings = service.embed_texts([chunk.text for chunk in document.chunks])
    return DocumentIndex(
        document_fingerprint=document.fingerprint,
        model_name=service.model_name,
        chunk_ids=tuple(chunk.chunk_id for chunk in document.chunks),
        embeddings=embeddings,
    )


def check_index(index: DocumentIndex, document: ProcessedDocument) -> None:
    """Reject an index whose fingerprint or chunk ids differ from the document's."""
    if (
        index is None
        or index.document_fingerprint != document.fingerprint
        or index.chunk_ids != tuple(chunk.chunk_id for chunk in document.chunks)
    ):
        raise IndexMismatchError("The search index does not belong to the loaded PDF.")


def search(index, document, query, service, top_k=DEFAULT_TOP_K) -> list[SearchResult]:
    """Embed the query and return the best top_k results, highest score first."""
    if document is None:
        raise NoDocumentError("Upload a PDF first.")
    if not isinstance(query, str) or not query.strip():
        raise EmptyQueryError("Please enter a question to search for.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    check_index(index, document)

    query_vector = service.embed_query(query.strip())
    scores = cosine_similarity(query_vector, index.embeddings)
    order = np.argsort(-scores, kind="stable")[:top_k]

    results = []
    for rank, row in enumerate(order, start=1):
        chunk = document.get_chunk(index.chunk_ids[row])
        results.append(
            SearchResult(
                rank=rank,
                chunk_id=chunk.chunk_id,
                source_filename=chunk.source_filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=float(scores[row]),
            )
        )
    return results
