"""Convert text into embedding vectors with a local model on the CPU.

The first use downloads sentence-transformers/all-MiniLM-L6-v2 (about 90 MB)
from Hugging Face; afterwards it is loaded from the local cache. Vectors are
not normalized here: the retriever computes cosine similarity explicitly.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
DEVICE = "cpu"
BATCH_SIZE = 32


class EmbeddingError(Exception):
    """Base class; every message is written for users."""


class EmbeddingInputError(EmbeddingError):
    """Nothing (or something that is not text) was given to embed."""


class EmbeddingModelUnavailableError(EmbeddingError):
    """The embedding model could not be installed, downloaded or run."""


class EmbeddingResourceError(EmbeddingError):
    """Not enough memory to load or run the model."""


class InvalidEmbeddingError(EmbeddingError):
    """The model returned vectors of the wrong shape or with invalid values."""


class TextEncoder(Protocol):
    """The one method needed from a model; the real model and test fakes both have it."""

    def encode(self, sentences, **kwargs) -> Any: ...


@lru_cache(maxsize=2)
def load_model(model_name: str = MODEL_NAME, device: str = DEVICE):
    """Load the model once per process and check its dimension."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingModelUnavailableError(
            "The sentence-transformers library is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        model = SentenceTransformer(model_name, device=device)
    except MemoryError as exc:
        raise EmbeddingResourceError("Not enough memory to load the embedding model.") from exc
    except Exception as exc:
        logger.warning("Embedding model could not be loaded: %s", type(exc).__name__)
        raise EmbeddingModelUnavailableError(
            "The embedding model could not be loaded. The first run needs an internet "
            "connection to download it (about 90 MB)."
        ) from exc

    dimension = model.get_sentence_embedding_dimension()
    if dimension != EMBEDDING_DIM:
        raise InvalidEmbeddingError(
            f"The embedding model returns {dimension}-dimensional vectors, expected {EMBEDDING_DIM}."
        )
    return model


def validate_embedding_matrix(matrix, expected_rows=None, dimension=EMBEDDING_DIM) -> np.ndarray:
    """Check shape, row count, finiteness and non-zero length; return float32."""
    try:
        array = np.asarray(matrix, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise InvalidEmbeddingError("The embedding model returned invalid vectors.") from exc
    if array.ndim != 2 or array.shape[1] != dimension:
        raise InvalidEmbeddingError(
            f"Expected vectors of length {dimension}, got shape {array.shape}."
        )
    if expected_rows is not None and array.shape[0] != expected_rows:
        raise InvalidEmbeddingError(
            f"Expected {expected_rows} vectors, got {array.shape[0]}."
        )
    if not np.all(np.isfinite(array)):
        raise InvalidEmbeddingError("The embedding model returned non-finite values.")
    if array.shape[0] and np.any(np.linalg.norm(array, axis=1) == 0):
        raise InvalidEmbeddingError("The embedding model returned an all-zero vector.")
    return array


class EmbeddingService:
    """Embeds texts and queries with one consistent model."""

    def __init__(self, model: TextEncoder | None = None, model_name: str = MODEL_NAME,
                 batch_size: int = BATCH_SIZE):
        self._model = model
        self.model_name = model_name
        self.batch_size = batch_size

    @property
    def model(self) -> TextEncoder:
        if self._model is None:
            self._model = load_model(self.model_name)
        return self._model

    def embed_texts(self, texts) -> np.ndarray:
        """Embed many texts in one batched call."""
        if isinstance(texts, str) or not isinstance(texts, (list, tuple)):
            raise EmbeddingInputError("Texts to embed must be given as a list.")
        texts = list(texts)
        if not texts:
            raise EmbeddingInputError("There is no text to embed.")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise EmbeddingInputError("Every text to embed must be non-empty.")

        model = self.model
        try:
            output = model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=False,
            )
        except EmbeddingError:
            raise
        except MemoryError as exc:
            raise EmbeddingResourceError("Not enough memory to compute embeddings.") from exc
        except Exception as exc:
            logger.warning("Embedding failed: %s", type(exc).__name__)
            raise EmbeddingModelUnavailableError(
                "The embedding model failed while processing the text."
            ) from exc
        return validate_embedding_matrix(output, expected_rows=len(texts))

    def embed_query(self, query) -> np.ndarray:
        """Embed one query and return its vector."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingInputError("The search query is empty.")
        return self.embed_texts([query.strip()])[0]
