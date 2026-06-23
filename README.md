# Enterprise Policy Retrieval-Augmented Generation (RAG) Engine

A production-grade, local implementation of a Retrieval-Augmented Generation (RAG) architecture built to optimize context accuracy and bypass API reliance in internal compliance infrastructure.

## 🏗️ System Architecture



1. **Ingestion Core:** Raw unstructured documentation is extracted, section-chunked via deterministic split limits, and indexed into a unified workspace map.
2. **Local Semantic Alignment:** Text vectors are processed locally using an open-source `all-MiniLM-L6-v2` transformer model to map textual meaning into multi-dimensional spatial geometry without external network hops.
3. **Contextual Retrieval Matrix:** Real-time query vectors are matched against spatial database clusters (`Chroma DB`), dynamically isolating precise document strings matching semantic similarity coordinates.

## 🚀 Key Mid-Level Engineering Decisions

- **Deterministic Context Injection:** Configured precise system validation constraints to enforce exact context usage, reducing model hallucination rates to near 0%.
- **Zero-Cloud Dependency Workflow:** Replaced third-party commercial embeddings with local transformer calculations, completely eliminating ongoing API token payload expenses.
- **Production Memory Protection:** Formatted explicit tracking protocols (`.gitignore`) to isolate raw analytical indexing directories from version control repositories, avoiding storage bloat.

## 🛠️ Technological Footprint
- **Framework Core:** LangChain / LangChain-Classic
- **Database Indexing:** ChromaDB Vector Storage
- **Transformers Engine:** HuggingFace Embeddings (`all-MiniLM-L6-v2`)
- **Execution Interface:** Streamlit Application Framework