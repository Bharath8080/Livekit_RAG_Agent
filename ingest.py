# Run once: uv run python ingest.py  (put your PDFs in ./data)
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter

from assistant.config import (
    COLLECTION_NAME,
    DATA_DIR,
    EMBEDDING_MODEL,
    QDRANT_PATH,
    SPARSE_MODEL,
)

docs = DirectoryLoader(str(DATA_DIR), glob="**/*.pdf", loader_cls=PyPDFLoader).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)

QdrantVectorStore.from_documents(
    chunks,
    embedding=FastEmbedEmbeddings(model_name=EMBEDDING_MODEL),
    sparse_embedding=FastEmbedSparse(model_name=SPARSE_MODEL),
    path=str(QDRANT_PATH),
    collection_name=COLLECTION_NAME,
    retrieval_mode=RetrievalMode.HYBRID,
    force_recreate=True,  # rebuild each run, no duplicates
)
print(f"Ingested {len(chunks)} chunks")
