Embedding model: `all-MiniLM-L6-v2` · 78 chunks · 48 answerable questions

| Retriever | Hit@1 | Hit@3 | MRR@5 | Doc Hit@1 |
|---|---|---|---|---|
| bm25 | 0.62 | 0.71 | 0.67 | 0.75 |
| dense | 0.83 | 1.00 | 0.91 | 0.94 |
| hybrid | 0.65 | 0.83 | 0.74 | 0.85 |

Abstention at cosine threshold 0.35: refused 5/8 unanswerable questions, wrongly refused 2/48 answerable ones.
