# Finance Advisor Voice Assistant

A real-time LiveKit + LangChain Finance Advisor voice agent powered by Groq, AssemblyAI STT, Fish Audio TTS, hybrid Qdrant RAG (`search_docs`), and live Tavily web search (`tavily_search`).

## Project Structure

- `agent.py` — LiveKit `AgentServer` entrypoint and voice pipeline
- `ingest.py` — Indexes PDFs from `data/` into the local `qdrant_db` collection
- `assistant/` — Modular config and LangGraph agent (`search_docs` + `TavilySearch`)
- `tests/` — Standalone benchmarks (`eval_retrieval.py`, `eval_routing.py`)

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

## Benchmarks

Run the standalone evaluation scripts in `tests/`:

```powershell
uv run python tests/eval_retrieval.py   # 50-question Qdrant retrieval eval (Dense vs. Hybrid)
uv run python tests/eval_routing.py     # 64-query LangGraph routing, refusal & 50-question RAG eval
```

### Retrieval Evaluation (`n=50`, 27 chunks across 4 PDFs)

- **`Hit@3` / `Keyword Recall@3`:** Checks whether the expected source PDF and all required answer facts (numbers, dates, terms) appear in the **top 3 retrieved chunks**. We evaluate at `k=3` (instead of `Recall@5`) to match the agent's `search_docs(..., k=3)` setting.

| Mode | Hit@3 | Keyword Recall@3 | p50 | p95 |
| --- | --- | --- | --- | --- |
| Dense (`bge-small-en-v1.5`) | 100.0% (50/50) | 100.0% | 44.5 ms | 78.8 ms |
| **Hybrid (`bge-small` + `Qdrant/bm25`)** | **100.0% (50/50)** | **100.0%** | **45.3 ms** | **55.3 ms** |

### Agent Routing & Latency (`n=64`, Groq `openai/gpt-oss-20b` + Tavily)

| Metric | Result |
| --- | --- |
| Tool Routing Accuracy | **98.4% (63/64)** |
| Out-of-Domain Refusal Rate | **100.0% (5/5)** |
| RAG Answer Accuracy (`n=50`) | **92.0% (46/50)** |
| RAG Turn Latency | **p50: 906 ms \| p95: 1,257 ms** |
| Web Search Latency (`tavily_search`) | **p50: 1,476 ms \| p95: 2,072 ms** |
| No-Tool / Refusal Latency | **p50: 291 ms \| p95: 504 ms** |

### End-to-End Voice Latency (LiveKit Agents)

| Setup | E2E Latency | Key Breakdown |
| --- | --- | --- |
| **LiveKit Cloud `ap-south` (Cascaded)** | **1.00s – 1.52s** *(RAG / memory)*<br>**2.61s – 3.01s** *(Tavily web, before fix)* | `end_of_turn: 285–433 ms` · `tts_ttfb: 403–443 ms` |
| **Local console (Cascaded)** | **1.54s – 1.82s** | `end_of_turn: 448–674 ms` · `llm_ttft: 620–632 ms` |