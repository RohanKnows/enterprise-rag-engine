"""Streamlit UI: `streamlit run app.py`."""

import streamlit as st

from rag import config
from rag.chunking import load_corpus
from rag.embeddings import get_embedder
from rag.generator import get_generator
from rag.pipeline import RAGPipeline
from rag.retriever import build_retriever

st.set_page_config(page_title="Policy RAG Engine", layout="wide")
st.title("Policy Q&A with cited sources")
st.caption("Semantic retrieval (MiniLM embeddings) over a sample company policy corpus, with cited sources.")

generator_name = st.sidebar.selectbox("Answer generator", ["extractive", "ollama", "openai"])
st.sidebar.markdown("`ollama` needs a local Ollama server; `openai` reads `LLM_API_KEY` and `LLM_BASE_URL`.")


@st.cache_resource
def load_retriever():
    chunks = load_corpus(config.CORPUS_DIR)
    return build_retriever(config.DEFAULT_RETRIEVER, chunks, get_embedder(config.DEFAULT_EMBEDDER))


question = st.text_input("Ask about the policies", placeholder="How many quotes do I need for a USD 20,000 purchase?")
if question:
    pipeline = RAGPipeline(load_retriever(), get_generator(generator_name), config.TOP_K, config.MIN_SCORE["minilm"])
    with st.spinner("Searching the policies..."):
        answer = pipeline.ask(question)
    (st.warning if answer.abstained else st.success)(answer.text)
    st.subheader("Sources")
    for i, hit in enumerate(answer.sources, 1):
        label = f"[{i}] {hit.chunk.title} > {hit.chunk.section}" + ("  (cited)" if i in answer.cited else "")
        with st.expander(label):
            st.write(hit.chunk.text)
