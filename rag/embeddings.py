"""Embedding back-ends. The default is a local sentence-transformers model (no API cost)."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> Embedder: ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class SentenceTransformerEmbedder:
    """Local transformer embeddings, e.g. all-MiniLM-L6-v2 (downloaded once, then offline)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # imported lazily: heavy dependency

        self.name = model_name.split("/")[-1]
        self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> SentenceTransformerEmbedder:
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False))


class TfidfEmbedder:
    """Lightweight TF-IDF vectors. Used in tests and as an offline baseline."""

    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")

    def fit(self, texts: list[str]) -> TfidfEmbedder:
        self._vec.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalise(self._vec.transform(texts).toarray())


def get_embedder(name: str) -> Embedder:
    if name == "tfidf":
        return TfidfEmbedder()
    if name in {"minilm", "all-MiniLM-L6-v2"}:
        return SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    return SentenceTransformerEmbedder(name)
