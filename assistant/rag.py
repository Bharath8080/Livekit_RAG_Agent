from langchain.agents import create_agent
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_tavily import TavilySearch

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
    """Build the LangGraph Finance Advisor voice agent (RAG + Tavily Search)."""
    vs = QdrantVectorStore.from_existing_collection(
        embedding=FastEmbedEmbeddings(model_name=EMBEDDING_MODEL),
        sparse_embedding=FastEmbedSparse(model_name=SPARSE_MODEL),
        path=str(QDRANT_PATH),
        collection_name=COLLECTION_NAME,
        retrieval_mode=RetrievalMode.HYBRID,
    )

    @tool
    def search_docs(query: str) -> str:
        """Search indexed banking policy PDFs (limits, fees, fraud liability, cyber crime helplines like 1930, FD/tax rules)."""
        docs = vs.similarity_search(query, k=3)
        pages = [doc.page_content for doc in docs]
        return "\n\n".join(pages)

    tavily_search = TavilySearch(max_results=4, search_depth="basic")

    return VoiceGraph(
        create_agent(
            model=ChatGroq(
                model=LLM_MODEL,
                temperature=0.03,
                reasoning_effort="low",
                streaming=True,
            ),
            tools=[search_docs, tavily_search],
            system_prompt=(
                "You are a friendly Finance Advisor voice assistant. "
                "For greetings and small talk, greet the user as their Finance Advisor and ask how you can help. "
                "Digital fraud, unauthorized transactions, scam reporting, and cyber crime helplines (1930 / cybercrime.gov.in) "
                "ARE in-scope banking topics—NEVER decline them as off-topic. "
                "If a question is truly outside banking or personal finance (like sports, cooking, or coding), politely say: "
                "'Sorry, I can only help with banking and personal finance advice.' "
                "ALWAYS call `search_docs` first for ANY question about banking policies, transfer limits, "
                "loans, CIBIL scores, credit cards, fees, fraud liability, cyber crime, helplines (1930), or FD/tax rules—never answer these from memory. "
                "Use `tavily_search` for live financial data: RBI repo rates, current bank FD or loan rates, "
                "gold or silver prices, USD/INR forex, Nifty/Sensex or mutual fund updates, "
                "and the latest RBI, SEBI, or income tax updates. "
                "Call `tavily_search` at most once per question and answer from its results. "
                "Never guess or fabricate numbers. If information is missing, say you don't know. "
                "Reply in 1–3 short, natural spoken sentences without lists or markdown. "
                "Never mention tools or web search."
            ),
        )
    )
