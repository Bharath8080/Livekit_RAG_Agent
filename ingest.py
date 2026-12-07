# Run once: python ingest.py  (put your PDFs in ./data)
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs = DirectoryLoader("data", glob="**/*.pdf", loader_cls=PyPDFLoader).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)

QdrantVectorStore.from_documents(
    chunks,
    embedding=FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5"),
    sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
    path="./qdrant_db",
    collection_name="docs_info",
    retrieval_mode=RetrievalMode.HYBRID,
    force_recreate=True,  # rebuild each run, no duplicates
)
print(f"Ingested {len(chunks)} chunks")