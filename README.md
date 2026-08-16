<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:1E3A5F,100:3FA796&height=250&section=header&text=AI%20Job-Hunter%20Copilot&fontSize=65&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=Grounded%20RAG%20%2B%20a%20LangGraph%20agent%20over%20a%20live%20job-search%20corpus&descAlignY=58&descSize=18&descColor=ffffff" alt="AI Job-Hunter Copilot" width="100%"/>
</p>

A grounded retrieval-augmented generation system that started as a general-purpose RAG pipeline and grew into a real agent: it answers questions, ranks live-scraped job leads, and drafts cover letters — all sourced only from a private corpus, with citations, never invented.

---

## Architecture

```
Query
  → Intent classification (LangGraph agent: answer / rank / draft)
  → answer/draft: Hybrid Retrieval (BM25 sparse + real semantic vector search, RRF fusion,
                  recency-weighted, near-duplicate chunks collapsed)
                  → Reranking (Cohere API, or a local embedding-similarity fallback)
  → rank: loads the scored-leads corpus directly (a vague query like
          "rank my leads" shares almost no vocabulary with the lead
          documents, so similarity search reliably misses it)
  → Claude generation, grounded strictly to retrieved context
  → Citation verification (does each cited claim actually appear in its cited source?)
  → Answer + source citations + confidence state
```

**Real hybrid retrieval, not a lexical trick wearing a "dense" label.** BM25 sparse scoring fused (RRF) with genuine semantic search — local embeddings ([fastembed](https://github.com/qdrant/fastembed), ONNX, no torch, no API key) indexed in a real persistent vector database ([Chroma](https://www.trychroma.com/), embedded, no server to run). A process restart on an unchanged corpus loads the existing index instead of re-embedding from scratch. No Pinecone required to run it (documented but unimplemented). Generation is a dependency-free `urllib` call to an Anthropic Messages API-compatible endpoint (configurable base URL/model, so it can be pointed at a proxy or alternate provider without touching code). The one real framework dependency is **LangGraph**, used for the agent's intent-routing state machine.

## Why hybrid retrieval, and why a real agent instead of one Q&A endpoint

Stock LLMs hallucinate on private data. This system grounds every answer in retrieved source passages and cites them — but the more interesting problem it solves is that **not every query is a similarity search**. "Rank my top 3 leads" shares almost no vocabulary with lead documents (which contain `Company:` / `Score: 87/100`, not the word "rank"), so lexical or dense retrieval alone reliably misses it. The LangGraph agent classifies intent first and takes a different path for `rank` (load the scored-leads corpus directly) versus `answer`/`draft` (real retrieval + reranking) — a real bug this caught and fixed, not a theoretical design choice.

## Features

- **Hybrid retrieval** — BM25 sparse scoring + real local semantic embeddings in a persistent Chroma vector DB, fused via RRF, recency-weighted (fresher docs rank slightly higher), near-duplicate chunks collapsed before the final cut
- **LangGraph agent** — classifies each query as `answer`, `rank`, or `draft` and routes accordingly, rather than forcing every request through one generic RAG path
- **Citation verification** — every `[Source: X]` claim is checked two ways: did the model cite a source that actually exists in the retrieved context, and does that source's content actually semantically support the claim (embedding similarity, not just trust)
- **Confidence states** — every answer carries `high_confidence` / `medium_confidence` / `insufficient_evidence`, derived from real signals (rerank score, source count, citation-check results), not a second LLM call
- **Deterministic eval benchmark** (`/eval/run`) — a small hand-curated Q&A set run through the real pipeline end to end, reporting measured retrieval hit rate, citation support rate, confidence distribution, and latency — no LLM judge dependency
- **Isolated public demo corpus** — a second, completely separate stack (`/demo/ask`) indexed only from real public job postings, so it can be tried without ever exposing the private corpus
- **Cover letter drafting** — grounds every claim in the actual candidate background and job details present in the retrieved context; explicitly instructed not to invent employers or details
- **Lead ranking** — only ranks entries with a real, explicit `Score: N/100` field from live-scraped leads, refusing to substitute anything else if none are present
- **MCP server** (`mcp_server.py`) — exposes the whole agent as a single `ask_job_leads` tool directly inside Claude Code
- **Ragas evaluation** (optional, unwired) — faithfulness ≥ 0.75, answer relevancy ≥ 0.80; the deterministic benchmark above is what actually runs today
- **Next.js chat frontend** — `/chat` endpoint wired to a real UI, not just a curl-only API

## Quick Start

```bash
git clone https://github.com/albatrossflyon-coder/rag-system
cd rag-system
python -m venv venv313
venv313\Scripts\activate      # Windows; source venv313/bin/activate elsewhere
pip install -r requirements.txt
cp .env.example .env           # Add ANTHROPIC_API_KEY at minimum
```

Drop markdown/JSON documents into `data/corpus/`, then:

```bash
# Start the API server (also powers the MCP server + Next.js frontend)
cd api && python main.py

# Ask a grounded question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What does the contract say about payment terms?"}'

# Agent-routed chat (answer / rank / draft, auto-classified)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "rank my top 3 leads"}'

# Same pipeline, isolated public demo corpus -- never touches the private one
curl -X POST http://localhost:8000/demo/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What remote software jobs are available?"}'

# Real, measured quality numbers -- not vibes
curl http://localhost:8000/eval/run

# Query without the server (local pipeline)
python query_local.py "What is MCP?" --answer

# Frontend
cd frontend && npm install && npm run dev
```

## Configuration

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Claude generation + intent classification (an API key for whatever endpoint `ANTHROPIC_BASE_URL` points at) |
| `ANTHROPIC_BASE_URL` | No | Defaults to `https://api.anthropic.com/v1/messages`. Point at any Anthropic Messages API-compatible endpoint |
| `ANTHROPIC_MODEL` | No | Defaults to `claude-sonnet-4-6` |
| `COHERE_API_KEY` | No | Cohere reranking (falls back to local embedding-similarity reranking) |
| `PINECONE_API_KEY` | No | Documented, not currently wired — local BM25 + Chroma retrieval is what actually runs |
| `RETRIEVAL_TOP_K` / `RERANK_TOP_K` | No | Defaults: 10 / 5 |
| `CHUNK_MAX_TOKENS` / `CHUNK_OVERLAP` | No | Defaults: 1024 / 100 |
| `DEMO_CORPUS_PATH` | No | Defaults to `data/corpus-demo/` — the isolated public demo corpus |

## Project Structure

```
rag-system/
├── api/main.py              # FastAPI — /ask, /demo/ask, /chat, /eval/run, /health, /metrics
├── mcp_server.py             # ask_job_leads MCP tool for Claude Code
├── eval_benchmark.py          # Deterministic quality benchmark, no LLM judge
├── ingest_job_hunter_leads.py # Pulls live scored leads from job-hunter into the corpus
├── ingest_vault_notes.py      # Pulls curated career-relevant notes from the Obsidian vault
├── fetch_public_demo_data.py  # Pulls real public postings into the isolated demo corpus
├── src/
│   ├── agent/graph.py        # LangGraph intent router: answer / rank / draft
│   ├── retrieval/            # BM25 + real semantic vector search (fastembed + Chroma), RRF
│   ├── reranking/            # Cohere or local embedding-similarity reranking
│   ├── generation/           # Anthropic Messages API-compatible calls, grounded + cited
│   ├── ingestion/             # Document loading (recursive) + semantic chunking
│   ├── verification/          # Citation existence/support checks + confidence states
│   └── evaluation/            # Ragas faithfulness + relevance scoring (optional, unwired)
├── frontend/                  # Next.js chat UI
├── data/corpus/                # Private source documents (markdown/JSON)
├── data/corpus-demo/            # Public demo corpus, fully isolated from the private one
└── query_local.py              # CLI query tool, no server needed
```

## Author

[Chris Brown](https://albatrossai.online)  
[Portfolio](https://chrisbrown-dev.vercel.app)
