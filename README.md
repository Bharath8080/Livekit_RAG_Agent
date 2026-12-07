# PDF RAG voice assistant

This project includes a simple LiveKit voice agent that answers questions using a
local Qdrant index built from a PDF. LangChain's `create_agent` provides the
Groq-powered RAG tool, and LiveKit's LangChain adapter connects it to voice.

## Setup

Copy `.env.example` to `.env` and fill in the LiveKit and Groq credentials.
Install the project dependencies:

```powershell
uv sync
```

## Index PDFs

By default, ingestion recursively indexes every PDF in `data/`:

```powershell
uv run python ingest.py
```

You can provide a different directory:

```powershell
uv run python ingest.py path\to\pdfs
```

Ingestion recreates the hybrid `docs_info` collection in the local `qdrant_db` directory.
Run ingestion again whenever you want to replace the indexed PDFs.
Local Qdrant storage is single-process: stop the agent before re-ingesting or
starting another agent process that uses the same database.

## Run the voice agent

Run in terminal console mode:

```powershell
uv run python agent.py console
```

Run as a LiveKit development agent:

```powershell
uv run python agent.py dev
```