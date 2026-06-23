import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# 1. Locate folders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
document_path = os.path.join(BASE_DIR, "docs", "handbook.txt")
persist_db_path = os.path.join(BASE_DIR, "chroma_db")

print("🔄 Starting document processing pipeline...")

# 2. Read the text document
loader = TextLoader(document_path)
raw_documents = loader.load()

# 3. Chop the text into clean chunks
text_splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=30)
documents = text_splitter.split_documents(raw_documents)
print(f"📝 Split handbook into {len(documents)} distinct sections.")

print("🤖 Loading free local embedding engine ('all-MiniLM-L6-v2')...")
# This loads a highly optimized, completely free translation matrix right onto your Mac
local_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("📦 Indexing chunks into local Chroma Vector Database...")
# Save everything into a local folder called chroma_db
db = Chroma.from_documents(
    documents=documents, 
    embedding=local_embeddings, 
    persist_directory=persist_db_path
)

print("✅ SUCCESS! Your Vector Database is built and saved on your computer!")
