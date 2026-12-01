"""End-to-end question answering: retrieve, decide whether to answer, generate with citations."""

from __future__ import annotations

from .generator import NOT_FOUND, Answer, parse_citations


class RAGPipeline:
    def __init__(self, retriever, generator, top_k: int = 4, min_score: float = 0.3) -> None:
        self.retriever, self.generator = retriever, generator
        self.top_k, self.min_score = top_k, min_score

    def should_abstain(self, hits) -> bool:
        """Refuse when even the best chunk is a weak semantic match, instead of guessing."""
        if not hits:
            return True
        best = hits[0].dense_score if hits[0].dense_score is not None else hits[0].score
        return best < self.min_score

    def ask(self, question: str) -> Answer:
        hits = self.retriever.search(question, k=self.top_k)
        if self.should_abstain(hits):
            return Answer(NOT_FOUND, hits, [], abstained=True)
        text = self.generator.generate(question, hits)
        abstained = NOT_FOUND.lower() in text.lower()
        return Answer(text, hits, parse_citations(text, len(hits)), abstained)
