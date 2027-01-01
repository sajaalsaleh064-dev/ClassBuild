"""RAG retrieval: read, clean, chunk, embed and search an uploaded PDF.

Independent of Streamlit and never calls Groq.
"""

from classbuild.rag.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_pages,
    chunk_text,
)
from classbuild.rag.document_state import (
    COURSE_MATERIAL_KEY,
    DOC_KEY,
    DOC_STATUS_KEY,
    INDEX_KEY,
    SEARCH_KEY,
    MaterialStatus,
    attach_material_to_course,
    clear_learning_material,
    material_for_course,
    sync_learning_material,
)
from classbuild.rag.embeddings import (
    BATCH_SIZE,
    DEVICE,
    EMBEDDING_DIM,
    MODEL_NAME,
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingModelUnavailableError,
    EmbeddingResourceError,
    EmbeddingService,
    InvalidEmbeddingError,
    TextEncoder,
    load_model,
    validate_embedding_matrix,
)
from classbuild.rag.models import DocumentChunk, PageText, ProcessedDocument
from classbuild.rag.pdf_processor import (
    MAX_FILE_SIZE_MB,
    CorruptedPDFError,
    EmptyFileError,
    EncryptedPDFError,
    FileTooLargeError,
    InvalidFileError,
    NoExtractableTextError,
    PDFProcessingError,
    clean_text,
    extract_pages,
    fingerprint,
    process_pdf,
    validate_pdf_upload,
)
from classbuild.rag.retriever import (
    DEFAULT_TOP_K,
    DocumentIndex,
    EmptyQueryError,
    IndexMismatchError,
    NoDocumentError,
    RetrievalError,
    SearchResult,
    build_index,
    check_index,
    cosine_similarity,
    search,
)
from classbuild.rag.search_state import (
    SearchOutcome,
    current_results,
    get_or_build_index,
    has_current_index,
    run_search,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE", "DEFAULT_CHUNK_OVERLAP", "chunk_text", "chunk_pages",
    "DOC_KEY", "DOC_STATUS_KEY", "COURSE_MATERIAL_KEY", "INDEX_KEY", "SEARCH_KEY",
    "MaterialStatus", "sync_learning_material", "clear_learning_material",
    "attach_material_to_course", "material_for_course",
    "MODEL_NAME", "EMBEDDING_DIM", "DEVICE", "BATCH_SIZE",
    "EmbeddingError", "EmbeddingInputError", "EmbeddingModelUnavailableError",
    "EmbeddingResourceError", "InvalidEmbeddingError", "TextEncoder",
    "load_model", "validate_embedding_matrix", "EmbeddingService",
    "PageText", "DocumentChunk", "ProcessedDocument",
    "MAX_FILE_SIZE_MB", "PDFProcessingError", "InvalidFileError", "FileTooLargeError",
    "EmptyFileError", "CorruptedPDFError", "EncryptedPDFError", "NoExtractableTextError",
    "fingerprint", "validate_pdf_upload", "clean_text", "extract_pages", "process_pdf",
    "DEFAULT_TOP_K", "RetrievalError", "EmptyQueryError", "NoDocumentError",
    "IndexMismatchError", "DocumentIndex", "SearchResult", "cosine_similarity",
    "build_index", "check_index", "search",
    "SearchOutcome", "has_current_index", "get_or_build_index", "run_search", "current_results",
]
