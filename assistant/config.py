from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
QDRANT_PATH = BASE_DIR / "qdrant_db"

COLLECTION_NAME = "docs_info"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
LLM_MODEL = "openai/gpt-oss-20b"
