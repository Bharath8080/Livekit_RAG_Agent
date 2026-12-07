import argparse
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data"
QDRANT_PATH = PROJECT_DIR / "qdrant_db"
COLLECTION_NAME = "docs_info"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"


def ingest_directory(data_dir: Path) -> int:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    documents = DirectoryLoader(
        str(data_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
    ).load()
    if not documents:
        raise ValueError(f"No PDF documents found in {data_dir}")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    ).split_documents(documents)
    if not chunks:
        raise ValueError(f"No text could be extracted from PDFs in {data_dir}")

    dense = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
    sparse = FastEmbedSparse(model_name=SPARSE_MODEL)
    QdrantVectorStore.from_documents(
        chunks,
        embedding=dense,
        sparse_embedding=sparse,
        path=str(QDRANT_PATH),
        collection_name=COLLECTION_NAME,
        retrieval_mode=RetrievalMode.HYBRID,
        force_recreate=True,
    )
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index PDFs from a directory into local Qdrant."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing PDFs (default: {DEFAULT_DATA_DIR})",
    )
    args = parser.parse_args()

    chunk_count = ingest_directory(args.directory.resolve())
    print(f"Ingested {chunk_count} chunks into {QDRANT_PATH}")


if __name__ == "__main__":
    main()
