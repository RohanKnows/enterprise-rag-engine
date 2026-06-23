import os
import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Setup local database reference anchors
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
persist_db_path = os.path.join(BASE_DIR, "chroma_db")

st.set_page_config(page_title="Enterprise Policy RAG Engine", layout="wide")
st.title("🤖 Enterprise Policy RAG Assistant")
st.write("This intelligence agent queries private vector index files to answer internal compliance questions.")

st.markdown("---")

# Spin up our underlying text coordinate matching engine
@st.cache_resource
def load_vector_db():
    local_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(persist_directory=persist_db_path, embedding_function=local_embeddings)

db = load_vector_db()
retriever = db.as_retriever(search_kwargs={"k": 1})

# Accept user input
user_query = st.text_input("💬 Ask a question about the corporate handbook:", placeholder="e.g., What is the remote work stipend?")

if user_query:
    with st.spinner("🔍 Executing semantic index scan..."):
        matched_docs = retriever.invoke(user_query)
        
        if matched_docs:
            extracted_context = matched_docs[0].page_content
            
            st.subheader("🎯 Retrieved Context Layer")
            st.info(f"**Document Segment Source Block:**\n\n {extracted_context}")
            
            st.markdown("---")
            st.subheader("💡 Generative System Response Blueprint")
            
            # Simple simulation of what the answer looks like based on the document facts
            st.success(
                f"**System Instructions Compiled:**\n\n"
                f"\"You are a strict compliance assistant. Use ONLY this extracted fact statement to answer the question: '{extracted_context}'.\"\n\n"
                f"**Response:**\n\n"
                f"Verified corporate guidance states: {extracted_context}"
            )
        else:
            st.error("❌ No matching text found in the vector database.")
