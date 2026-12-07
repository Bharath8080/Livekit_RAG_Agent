from langchain.agents import create_agent
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode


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
    # Settings must match ingest.py
    vs = QdrantVectorStore.from_existing_collection(
        embedding=FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5"),
        sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
        path="./qdrant_db",
        collection_name="docs_info",
        retrieval_mode=RetrievalMode.HYBRID,
    )

    @tool
    def search_docs(query: str) -> str:
        """Search the indexed PDFs for information relevant to the question."""
        return "\n\n".join(d.page_content for d in vs.similarity_search(query, k=4))

    return VoiceGraph(
        create_agent(
            model=ChatGroq(model="openai/gpt-oss-20b", temperature=0.2),
            tools=[search_docs],
            system_prompt=(
                "You are a friendly voice assistant that answers questions about the user's PDF documents. "
                "For any question about the documents, call search_docs first and answer only from what it returns. "
                "If the answer isn't there, say you don't know. Never guess or use outside knowledge. "
                "Reply in one to three short, natural spoken sentences, with no lists, markdown or symbols. "
                "Put the facts in your own words rather than reading the text word for word. "
                "Say numbers, dates and names the way a person would say them aloud. "
                "Don't mention tools, searching or the retrieval process. "
                "For greetings or small talk, reply briefly without searching. "
                "If the question is unclear, ask one short clarifying question."
            ),
        )
    )