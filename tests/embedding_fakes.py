"""Test doubles for the embedding model, so no test downloads it.

FakeEncoder builds 384-number vectors by counting a fixed list of keywords, so
texts on the same topic really are similar. A small constant in the last
dimension keeps every vector non-zero, while texts that share no keyword
still score close to 0. Every encode() call is recorded.
"""

from __future__ import annotations

import re

import numpy as np

from classbuild.rag.embeddings import EMBEDDING_DIM

KEYWORDS = [
    "python", "dynamic", "typed", "variable", "list", "tuple", "mutable", "immutable",
    "sequence", "function", "def", "loop", "while", "string", "dictionar", "integer",
    "parameter", "return", "kubernetes", "pod", "cluster", "container", "cooking",
    "recipe", "oven", "photosynthesis", "plant",
]
_PATTERNS = [re.compile(r"\b" + re.escape(k)) for k in KEYWORDS]
BIAS = 0.1


class FakeEncoder:
    def __init__(self, dimension=EMBEDDING_DIM):
        self.dimension = dimension
        self.calls: list[list[str]] = []

    def encode(self, sentences, **kwargs):
        sentences = list(sentences)
        self.calls.append(sentences)
        matrix = np.zeros((len(sentences), self.dimension), dtype=np.float32)
        for row, text in enumerate(sentences):
            lowered = text.lower()
            for col, pattern in enumerate(_PATTERNS):
                matrix[row, col] = len(pattern.findall(lowered))
            matrix[row, -1] = BIAS
        return matrix

    @property
    def texts_encoded(self) -> int:
        return sum(len(call) for call in self.calls)


class BrokenEncoder:
    """Returns a chosen bad output, or raises a chosen error."""

    def __init__(self, output=None, error=None):
        self.output = output
        self.error = error
        self.calls = 0

    def encode(self, sentences, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.output
