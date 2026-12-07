from functools import lru_cache
from pathlib import Path

from langchain.agents import create_agent
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode


class VoiceGraph:
    """Prevent raw tool output from being spoken by the voice agent."""

    def __init__(self, graph):
        self._g = graph

    def __getattr__(self, name):
        return getattr(self._g, name)

    async def astream(self, *args, **kwargs):
        async for item in self._g.astream(*args, **kwargs):
            token = item[0] if isinstance(item, tuple) else item
            if isinstance(token, ToolMessage):
                continue
            yield item


PROJECT_DIR = Path(__file__).resolve().parent
QDRANT_PATH = PROJECT_DIR / "qdrant_db"
COLLECTION_NAME = "docs_info"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"


@lru_cache(maxsize=1)
def build_graph():
    if not QDRANT_PATH.is_dir():
        raise FileNotFoundError(
            f"Qdrant database not found at {QDRANT_PATH}. Run ingest.py first."
        )

    dense = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
    sparse = FastEmbedSparse(model_name=SPARSE_MODEL)
    vector_db = QdrantVectorStore.from_existing_collection(
        embedding=dense,
        sparse_embedding=sparse,
        path=str(QDRANT_PATH),
        collection_name=COLLECTION_NAME,
        retrieval_mode=RetrievalMode.HYBRID,
    )
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})

    @tool
    def search_docs(query: str) -> str:
        """Search indexed PDFs using dense and BM25 retrieval."""
        documents = retriever.invoke(query)
        if not documents:
            return "No relevant information was found in the indexed PDF."
        return "\n\n".join(document.page_content for document in documents)

    graph = create_agent(
        model=ChatGroq(model="openai/gpt-oss-20b", temperature=0),
        tools=[search_docs],
        system_prompt=(
            "PDF voice assistant. Always call search_docs; cover all relevant points "
            "briefly with exact PDF wording, no lists. Else say you don't know."
        ),
    )
    return VoiceGraph(graph)
