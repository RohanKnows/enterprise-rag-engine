# Enterprise RAG Engine

[![CI](https://github.com/RohanKnows/enterprise-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/RohanKnows/enterprise-rag-engine/actions/workflows/ci.yml)

Question answering over company policy documents with **hybrid retrieval**, **cited answers** and **abstention** when the documents don't contain the answer. Retrieval quality is measured on a labelled question set on every push.

```
$ python -m rag.cli ask "Can I accept a 100 dollar gift from a supplier?"
Employees may accept gifts from clients or suppliers worth up to USD 50. [1] Cash and gift cards must never be accepted. [1]
 *[1] Code of Conduct > Gifts and hospitality
  [2] Procurement and Vendor Management > Purchase requests

$ python -m rag.cli ask "Who is the CEO?"
I couldn't find this in the policy documents.
```

## How it works

```mermaid
flowchart LR
    A[Markdown policies] --> B[Section-aware chunker]
    B --> C[MiniLM embeddings]
    B --> D[BM25 index]
    Q[Question] --> C2[Embed query]
    C2 --> E[Dense top-20]
    Q --> F[BM25 top-20]
    C --> E
    D --> F
    E --> G[Reciprocal Rank Fusion]
    F --> G
    G --> H{Best cosine score<br/>above threshold?}
    H -- no --> I[Refuse: not in the documents]
    H -- yes --> J[Generator with numbered sources]
    J --> K[Answer + citations]
```

1. **Chunking.** Each `## ` section becomes a chunk, with the document title and section name kept as metadata. Long sections are split with word overlap. Section boundaries match how policies are written, so a chunk answers one question.
2. **Retrieval.** Dense search uses `all-MiniLM-L6-v2`, which runs locally with no API cost. BM25 catches exact terms like amounts and policy names. The two rankings are merged with Reciprocal Rank Fusion.
3. **Abstention.** If the best chunk's cosine similarity is below a threshold, the engine says it couldn't find the answer instead of guessing.
4. **Generation.** There are three interchangeable back-ends:
   - `ollama`: a local LLM, e.g. `llama3.2:3b`.
   - `openai`: any OpenAI-compatible endpoint, configured with `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.
   - `extractive`: the default, needs no LLM. It returns the best-matching source sentences, so it cannot hallucinate.

   The LLM back-ends are told to answer only from the numbered sources and to cite them. Citations are parsed and checked against the sources returned.

## Evaluation

[`eval/questions.jsonl`](eval/questions.jsonl) has 48 answerable questions, each labelled with the document and section that answers it, plus 8 questions the corpus can't answer. The questions are paraphrased, for example "Can I work from Spain for a few weeks?" for the *Working from another country* section, so word matching alone isn't enough.

CI runs the evaluation with MiniLM embeddings on every push and writes the results to **[`eval/results.md`](eval/results.md)**.

Offline baseline with TF-IDF vectors in place of MiniLM (`python -m rag.cli eval --embedder tfidf`):

| Retriever | Hit@1 | Hit@3 | MRR@5 | Doc Hit@1 |
|---|---|---|---|---|
| BM25 | 0.62 | 0.71 | 0.67 | 0.75 |
| TF-IDF | 0.54 | 0.65 | 0.60 | 0.79 |
| Hybrid (BM25 + TF-IDF) | 0.54 | 0.69 | 0.62 | 0.77 |

Hit@k means the labelled section is in the top k results. Doc Hit@1 only requires the right document.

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
  retriever.py   dense, BM25 and hybrid (RRF) retrieval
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
- Next steps: measure answer faithfulness with an LLM judge, add a cross-encoder re-ranker, and support PDF and DOCX ingestion.
