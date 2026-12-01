import pytest

from rag import config
from rag.bm25 import BM25, tokenize
from rag.chunking import chunk_markdown, load_corpus
from rag.embeddings import TfidfEmbedder
from rag.evaluate import load_questions, retrieval_metrics
from rag.generator import NOT_FOUND, ExtractiveGenerator, build_messages, parse_citations
from rag.pipeline import RAGPipeline
from rag.retriever import build_retriever

DOC = "# Travel\n\nIntro text.\n\n## Hotels\nHotels cost at most 180 per night.\n\n## Flights\nEconomy for short flights."


@pytest.fixture(scope="module")
def chunks():
    return load_corpus(config.CORPUS_DIR)


def test_chunk_markdown_keeps_sections():
    out = chunk_markdown("travel", DOC)
    assert [c.section for c in out] == ["Overview", "Hotels", "Flights"]
    assert out[1].title == "Travel" and "180" in out[1].text


def test_long_sections_are_split_with_overlap():
    body = " ".join(f"w{i}" for i in range(250))
    out = chunk_markdown("d", f"# T\n\n## S\n{body}", max_words=100, overlap=20)
    assert len(out) == 3
    assert out[0].text.split()[-20:] == out[1].text.split()[:20]


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_markdown("d", DOC, max_words=10, overlap=10)


def test_bm25_prefers_matching_document():
    bm = BM25(["hotel price per night", "flight class economy", "gift register"])
    assert bm.scores("hotel night").argmax() == 0
    assert "the" not in tokenize("the hotel")


@pytest.mark.parametrize("kind", ["bm25", "dense", "hybrid"])
def test_retrievers_find_the_right_section(chunks, kind):
    r = build_retriever(kind, chunks, TfidfEmbedder())
    top = r.search("maximum hotel price per night", k=3)
    assert any(h.chunk.section == "Hotels" for h in top)


def test_retrieval_metrics_are_in_range(chunks):
    m = retrieval_metrics(build_retriever("bm25", chunks), load_questions(config.EVAL_FILE))
    assert m["n"] == 48 and 0 <= m["hit@1"] <= m["hit@3"] <= 1


def test_citation_parsing_ignores_out_of_range():
    assert parse_citations("Yes [1] and [3], not [9].", n_sources=4) == [1, 3]


def test_prompt_numbers_every_source(chunks):
    hits = build_retriever("bm25", chunks).search("hotel", k=2)
    user = build_messages("hotel?", hits)[1]["content"]
    assert "[1]" in user and "[2]" in user and "Question: hotel?" in user


def test_pipeline_answers_with_citations(chunks):
    r = build_retriever("hybrid", chunks, TfidfEmbedder())
    ans = RAGPipeline(r, ExtractiveGenerator(), min_score=0.12).ask("Can I accept a gift from a supplier worth 100 dollars?")
    assert not ans.abstained and ans.cited and "50" in ans.text


def test_pipeline_abstains_on_out_of_scope_question(chunks):
    r = build_retriever("hybrid", chunks, TfidfEmbedder())
    ans = RAGPipeline(r, ExtractiveGenerator(), min_score=0.12).ask("Who is the CEO?")
    assert ans.abstained and ans.text == NOT_FOUND
