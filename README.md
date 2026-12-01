# Enterprise RAG Engine

[![CI](https://github.com/RohanKnows/enterprise-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/RohanKnows/enterprise-rag-engine/actions/workflows/ci.yml)

Question answering over company policy documents with **semantic retrieval**, **cited answers** and **abstention** when the documents don't contain the answer. Dense, BM25 and hybrid retrieval are compared on a labelled question set on every push. On this corpus dense retrieval wins clearly, so it is the default.

```
$ python -m rag.cli ask "Can I accept a 100 dollar gift from a supplier?"
Employees may accept gifts from clients or suppliers worth up to USD 50. [1] Cash and gift cards must never be accepted. [1]
 *[1] Code of Conduct > Gifts and hospitality
```

When nothing in the corpus is a close enough match, it answers *"I couldn't find this in the policy documents."* instead of guessing.

## How it works

```mermaid
flowchart LR
    A[Markdown policies] --> B[Section-aware chunker]
    B --> C[MiniLM embeddings]
    B --> D[BM25 index]
    Q[Question] --> R{Retriever}
    C --> R
    D --> R
    R -->|dense default, bm25 or hybrid RRF| G[Top-k chunks]
    G --> H{Best cosine score<br/>above threshold?}
    H -- no --> I[Refuse: not in the documents]
    H -- yes --> J[Generator with numbered sources]
    J --> K[Answer + citations]
```

1. **Chunking.** Each `## ` section becomes a chunk, with the document title and section name kept as metadata. Long sections are split with word overlap. Section boundaries match how policies are written, so a chunk answers one question.
2. **Retrieval.** Three options:
   - Dense search with `all-MiniLM-L6-v2` (default). It runs locally with no API cost.
   - BM25 keyword search.
   - Hybrid: both rankings merged with Reciprocal Rank Fusion.
3. **Abstention.** If the best chunk's cosine similarity is below a threshold, the engine says it couldn't find the answer instead of guessing.
4. **Generation.** There are three interchangeable back-ends:
   - `ollama`: a local LLM, e.g. `llama3.2:3b`.
   - `openai`: any OpenAI-compatible endpoint, configured with `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.
   - `extractive`: the default, needs no LLM. It returns the best-matching source sentences, so it cannot hallucinate.

   The LLM back-ends are told to answer only from the numbered sources and to cite them. Citations are parsed and checked against the sources returned.

## Evaluation

[`eval/questions.jsonl`](eval/questions.jsonl) has 48 answerable questions, each labelled with the document and section that answers it, plus 8 questions the corpus can't answer. The questions are paraphrased, for example "Can I work from Spain for a few weeks?" for the *Working from another country* section, so word matching alone isn't enough.

Results with MiniLM embeddings, from CI ([`eval/results.md`](eval/results.md), regenerated on every push):

| Retriever | Hit@1 | Hit@3 | MRR@5 | Doc Hit@1 |
|---|---|---|---|---|
| BM25 | 0.62 | 0.71 | 0.67 | 0.75 |
| **Dense (MiniLM), default** | **0.83** | **1.00** | **0.91** | **0.94** |
| Hybrid (BM25 + MiniLM, RRF) | 0.65 | 0.83 | 0.74 | 0.85 |

Hit@k means the labelled section is in the top k results. Doc Hit@1 only requires the right document.

**What the numbers say:**
- Dense retrieval puts the right section in the top 3 for all 48 questions.
- Equal-weight hybrid fusion is *worse* than dense alone. The questions are paraphrased, so BM25's keyword matches are often wrong, and fusing them in demotes good dense results.
- Hybrid search is not automatically better. It needs tuning, or a re-ranker, for each corpus.

**Abstention** at a cosine threshold of 0.35: the engine refused 5 of the 8 unanswerable questions and wrongly refused 2 of the 48 answerable ones. A single threshold is a blunt tool (see Notes and limits).

## Run it

```bash
pip install -r requirements.txt
python -m rag.cli ask "How many quotes do I need for a 20000 dollar purchase?"
python -m rag.cli eval                 # retrieval + abstention metrics
streamlit run app.py                   # web UI

# with a local LLM
ollama pull llama3.2:3b
python -m rag.cli ask "When are promotions decided?" --generator ollama
```

Or with Docker: `docker build -t rag . && docker run -p 8501:8501 rag`.

## Project layout

```
rag/
  chunking.py    section-aware markdown chunking
  bm25.py        Okapi BM25 in NumPy
  embeddings.py  MiniLM (default) and TF-IDF embedders
  retriever.py   dense (default), BM25 and hybrid (RRF) retrieval
  generator.py   prompt building, Ollama / OpenAI-compatible / extractive back-ends, citation parsing
  pipeline.py    retrieve -> abstain or generate
  evaluate.py    Hit@k, MRR, abstention metrics
data/corpus/     12 sample policy documents
eval/            labelled questions and results
tests/           unit tests (run offline, no model downloads)
```

## Notes and limits

- The corpus is a **synthetic** set of 12 policy documents for a fictional company, written for this project so the evaluation labels are known.
- Abstention uses a single similarity threshold. A trained answerability classifier or an LLM-judged check would handle borderline questions better.
- Next steps:
  - a cross-encoder re-ranker on the top 10 results;
  - weighted fusion tuned on a separate validation split;
  - answer faithfulness measured with an LLM judge;
  - PDF and DOCX ingestion.
