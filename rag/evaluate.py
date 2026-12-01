"""Retrieval and abstention evaluation against a labelled question set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .retriever import DenseRetriever, HybridRetriever, build_retriever


def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def retrieval_metrics(retriever, questions: list[dict], k: int = 5) -> dict:
    """Section-level Hit@1, Hit@3, MRR@k and document-level Hit@1 over answerable questions."""
    hit1 = hit3 = doc_hit1 = rr = 0.0
    qs = [q for q in questions if q["answerable"]]
    for q in qs:
        hits = retriever.search(q["question"], k=k)
        ranks = [i for i, h in enumerate(hits, 1) if h.chunk.doc_id == q["doc_id"] and h.chunk.section == q["section"]]
        first = ranks[0] if ranks else None
        hit1 += first == 1
        hit3 += first is not None and first <= 3
        rr += 1 / first if first else 0
        doc_hit1 += bool(hits) and hits[0].chunk.doc_id == q["doc_id"]
    n = len(qs)
    return {"n": n, "hit@1": hit1 / n, "hit@3": hit3 / n, f"mrr@{k}": rr / n, "doc_hit@1": doc_hit1 / n}


def abstention_metrics(dense: DenseRetriever, questions: list[dict], threshold: float) -> dict:
    """How often the score threshold refuses unanswerable questions vs. wrongly refuses answerable ones."""
    top = np.array([dense.similarities(q["question"]).max() for q in questions])
    answerable = np.array([q["answerable"] for q in questions])
    refuse = top < threshold
    return {
        "threshold": threshold,
        "unanswerable_refused": f"{int(refuse[~answerable].sum())}/{int((~answerable).sum())}",
        "answerable_wrongly_refused": f"{int(refuse[answerable].sum())}/{int(answerable.sum())}",
    }


def run(chunks, embedder, questions: list[dict], threshold: float, k: int = 5) -> dict:
    results = {"embedder": embedder.name, "chunks": len(chunks), "retrieval": {}}
    results["retrieval"]["bm25"] = retrieval_metrics(build_retriever("bm25", chunks), questions, k)
    hybrid = build_retriever("hybrid", chunks, embedder)
    assert isinstance(hybrid, HybridRetriever)
    results["retrieval"]["dense"] = retrieval_metrics(hybrid.dense, questions, k)
    results["retrieval"]["hybrid"] = retrieval_metrics(hybrid, questions, k)
    results["abstention"] = abstention_metrics(hybrid.dense, questions, threshold)
    return results


def to_markdown(r: dict) -> str:
    rows = ["| Retriever | Hit@1 | Hit@3 | MRR@5 | Doc Hit@1 |", "|---|---|---|---|---|"]
    for name, m in r["retrieval"].items():
        rows.append(f"| {name} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | {m['mrr@5']:.2f} | {m['doc_hit@1']:.2f} |")
    a = r["abstention"]
    n = next(iter(r["retrieval"].values()))["n"]
    return (
        f"Embedding model: `{r['embedder']}` · {r['chunks']} chunks · {n} answerable questions\n\n"
        + "\n".join(rows)
        + f"\n\nAbstention at cosine threshold {a['threshold']}: refused {a['unanswerable_refused']} "
        f"unanswerable questions, wrongly refused {a['answerable_wrongly_refused']} answerable ones.\n"
    )
