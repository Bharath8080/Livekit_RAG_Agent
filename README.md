# Finance Advisor Voice Assistant

A real-time LiveKit + LangChain Finance Advisor voice agent powered by Groq, AssemblyAI STT, Fish Audio TTS, hybrid Qdrant RAG (`search_docs`), and live Tavily web search (`tavily_search`).

## Project Structure

- `agent.py` — LiveKit `AgentServer` entrypoint and voice pipeline
- `ingest.py` — Indexes PDFs from `data/` into the local `qdrant_db` collection
- `assistant/` — Modular config and LangGraph agent (`search_docs` + `TavilySearch`)

## Setup

Copy `.env.example` to `.env` and fill in your credentials (`LIVEKIT_*`, `GROQ_API_KEY`, `TAVILY_API_KEY`, `ASSEMBLYAI_API_KEY`, `FISH_API_KEY`).

Install dependencies:

```powershell
uv sync
```

## Index Banking PDFs

Ingestion recursively indexes every PDF in `data/` (`payments.pdf`, `loans_cards.pdf`, `fraud_rules.pdf`, `fd_tax.pdf`):

```powershell
uv run python ingest.py
```

Local Qdrant storage is single-process: stop any running agent before re-ingesting.

## Run the Voice Agent

Run in terminal console mode:

```powershell
uv run python agent.py console
```

Run as a LiveKit development agent:

```powershell
uv run python agent.py dev
```

Deploy updates to LiveKit Cloud:

```powershell
lk agent deploy
```


Deploy updates to LiveKit Cloud:

```powershell
lk agent deploy
```