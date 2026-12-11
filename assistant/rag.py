from langchain.agents import create_agent
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode

from assistant.config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    LLM_MODEL,
    QDRANT_PATH,
    SPARSE_MODEL,
)


class VoiceGraph:
    """Stops the voice agent from speaking raw tool output."""

    def __init__(self, graph):
        self._g = graph

    def __getattr__(self, name):
        return getattr(self._g, name)

    async def astream(self, *args, **kwargs):
        async for item in self._g.astream(*args, **kwargs):
            token = item[0] if isinstance(item, tuple) else item
            if not isinstance(token, ToolMessage):
                yield item


def build_graph():
    """Build the LangGraph voice RAG agent."""
    vs = QdrantVectorStore.from_existing_collection(
        embedding=FastEmbedEmbeddings(model_name=EMBEDDING_MODEL),
        sparse_embedding=FastEmbedSparse(model_name=SPARSE_MODEL),
        path=str(QDRANT_PATH),
        collection_name=COLLECTION_NAME,
        retrieval_mode=RetrievalMode.HYBRID,
    )

    @tool
    def search_docs(query: str) -> str:
        """Search the indexed PDFs for information relevant to the question."""
        docs = vs.similarity_search(query, k=3)
        pages = [doc.page_content for doc in docs]
        return "\n\n".join(pages)

    return VoiceGraph(
        create_agent(
            model=ChatGroq(model=LLM_MODEL, temperature=0.1, reasoning_effort=None, streaming=True),
            tools=[search_docs],
            system_prompt=(
                "You are a friendly banking & personal finance voice assistant. "
                "For policy, limit, fee, or tax questions, call `search_docs` first "
                "and answer only from retrieved context. Never guess or fabricate. "
                "If information is missing, say you don't know. Reply in 1–3 short, "
                "natural spoken sentences without lists or markdown. For greetings and "
                "small talk, respond normally without searching. Never mention tools or retrieval."
            ),
        )
    )
