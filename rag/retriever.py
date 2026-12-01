"""Dense, keyword (BM25) and hybrid retrieval over chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .chunking import Chunk
from .embeddings import Embedder


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    dense_score: float | None = None


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        texts = [c.embed_text for c in chunks]
        self.embedder = embedder.fit(texts)
        self.matrix = self.embedder.encode(texts)

    def similarities(self, query: str) -> np.ndarray:
        return self.matrix @ self.embedder.encode([query])[0]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        sims = self.similarities(query)
        top = np.argsort(-sims)[:k]
        return [Hit(self.chunks[i], float(sims[i]), float(sims[i])) for i in top]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25([c.embed_text for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self.bm25.scores(query)
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]


class HybridRetriever:
    """Reciprocal Rank Fusion of dense and BM25 rankings (Cormack et al., 2009)."""

    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever, rrf_k: int = 60, pool: int = 20) -> None:
        self.dense, self.bm25, self.rrf_k, self.pool = dense, bm25, rrf_k, pool
        self.chunks = dense.chunks

    def search(self, query: str, k: int = 5) -> list[Hit]:
        sims = self.dense.similarities(query)
        dense_rank = np.argsort(-sims)[: self.pool]
        bm25_rank = np.argsort(-self.bm25.bm25.scores(query))[: self.pool]
        fused: dict[int, float] = {}
        for ranking in (dense_rank, bm25_rank):
            for r, idx in enumerate(ranking):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (self.rrf_k + r + 1)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self.chunks[i], fused[i], float(sims[i])) for i in top]


def build_retriever(kind: str, chunks: list[Chunk], embedder: Embedder | None = None):
    if kind == "bm25":
        return BM25Retriever(chunks)
    if embedder is None:
        raise ValueError(f"'{kind}' retrieval needs an embedder")
    dense = DenseRetriever(chunks, embedder)
    if kind == "dense":
        return dense
    if kind == "hybrid":
        return HybridRetriever(dense, BM25Retriever(chunks))
    raise ValueError(f"Unknown retriever: {kind}")
