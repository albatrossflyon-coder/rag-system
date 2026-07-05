# Build Log — rag-system

RAG (Retrieval-Augmented Generation) system for employment and agent memory.

## What This Is
A Python-based RAG pipeline. Ingests documents, chunks them, stores embeddings, and answers queries. Built to help Chris get hired — feeds job listings, career context, and employment history to AI agents.

## Files
- `query_local.py` — query the RAG index locally
- `requirements.txt` — Python dependencies
- `test_chunking.py`, `test_corpus.py`, `test_ingestion.py` — test suite

## Status
- GitHub: github.com/albatrossflyon-coder/rag-system (public, pushed 2026-05-12)
- Local: C:\Repos\Albatross\rag-system
- Also exists at: G:\Other computers\My Laptop\Desktop\rag-system (old laptop)
- Phase 1 complete — ingestion and query working
- NOT a future concept. It exists and works.

## Pending
- [ ] Wire into Omni Dashboard as a query panel
- [ ] Feed employment history from C:\Chris-Pathway-to-Employment
- [ ] Connect to career-ops for job application drafting

## Session — 2026-07-05

**Verified Phase 1 still works** after ~2 months untouched: created `venv313`, installed `requirements.txt`, confirmed `query_local.py` gives grounded, correctly-cited answers against the original 7-doc corpus.

**Note on README accuracy**: README advertises "hybrid BM25 + dense vector (Chroma)" — actual `hybrid_retriever.py` implementation is BM25 + TF-IDF cosine similarity via hand-rolled RRF fusion, no neural embeddings, no Chroma/LangChain dependency at all (pure stdlib + optional `cohere`/`pinecone`). Reranking falls back to a term-overlap heuristic when `COHERE_API_KEY` is unset. This is honest, working, lightweight IR — just not literally what the README's stack line claims. Worth fixing the README wording or upgrading the dense side to real sentence-transformer embeddings before using this repo's README verbatim in interviews.

**Added `ingest_job_hunter_leads.py`**: pulls scored leads from `C:\Repos\job-hunter\pipeline_log.jsonl`, dedupes by (company, title) keeping the latest score, filters `score >= 70` (configurable via `--min-score`), writes `data/corpus/job-hunter-leads.json` in the `{text, metadata}` shape `CorpusLoader.load_json()` expects. First run: 87 unique leads ingested across job-hunter's accumulated history.

**Verified with live query**: "Which Anthropic roles scored highest and why?" correctly retrieved and cited the score-92 Anthropic listing, named the actual scoring rationale (7 Anthropic Academy certs, Claude Code projects, MCP expertise), and correctly noted context only contained one Anthropic listing rather than fabricating others.

**Next**: building a LangGraph agent layer on top of this (multi-step reasoning — ranking/matching/cover-letter drafting, not just single-shot Q&A), a minimal chat frontend, and an MCP tool wrapper — as part of turning this from a query tool into "AI Job-Hunter Copilot."

### Session 2 — 2026-07-05 — LangGraph agent + /chat endpoint

**Added `src/agent/graph.py`**: LangGraph `StateGraph` that classifies query intent (answer / rank / draft) via Claude, then routes to a different reasoning node per intent — plain grounded Q&A, ranking leads against the candidate profile, or drafting a cover letter for a specific lead. All three share the existing hybrid retriever + reranker.

**Refactored `claude_generator.py`**: extracted the raw Anthropic HTTP call into a standalone `call_claude()` function so the agent nodes and `ClaudeGenerator.generate()` share one implementation instead of duplicating the urllib boilerplate.

**Real bug caught during testing**: first "rank my top 3 leads" query returned a fabricated entry, because `job-listings-index.md` (a hand-picked wishlist of dream companies — Anthropic/ElevenLabs/Zapier/Vercel/Cohere, not real postings) explicitly told agents "query this file when asked about job leads," and out-competed the real `job-hunter-leads.json` data in retrieval. Fixed two ways: (1) relabeled that file's purpose to strategy/criteria reference only, pointing leads queries at `job-hunter-leads.json`; (2) tightened the rank node's system prompt to only rank entries with an explicit numeric `Score: N/100` field. Also widened retrieval (`top_k` 5→15, rerank pool doubled for rank/draft intents) since 5 candidates was too narrow to meaningfully compare leads. Re-tested after the fix — ranking and drafting both now correctly ground only in real scored leads.

**Added `/chat` endpoint** in `api/main.py` (POST, `{query}` → `{answer, sources, intent}`), sharing the module-level retriever/reranker with the existing `/ask`. Verified live over real HTTP: correctly identified the single best lead (Fieldguide, $170K-$220K, only one with salary above target) and gave a straight apply recommendation.

**Added `test_agent_manual.py`** — standalone smoke-test script for the agent (not part of the unittest suite), useful for quick manual verification without spinning up the API server.

### Session 3 — 2026-07-05 — Frontend + a real architectural fix caught via live browser testing

**Added `frontend/`**: minimal Next.js 16 + Tailwind 4 chat UI (same stack/config as the Skinstric project) — single page, message list, input box, calls `/chat`, renders markdown responses (`react-markdown` + `@tailwindcss/typography`) with an intent badge and source list per response. Verified: `npm run build` clean, then driven live in an actual browser (not just curl) end-to-end.

**Real bug caught during live browser testing, not just curl**: "Rank my top 3 leads" returned "no scored leads present in context" — a genuine retrieval-architecture gap. Lead-ranking queries are vague ("rank", "leads") and share almost no vocabulary with the lead documents themselves (which contain "Company:"/"Score:", never the word "lead"), so pure lexical BM25/TF-IDF retrieval unpredictably misses them entirely — this is a "list the whole dataset" operation, not a similarity search, and no amount of prompt tweaking fixes a retrieval-layer problem. **Fix**: for the "rank" intent, the graph now bypasses similarity search entirely and loads `job-hunter-leads.json` directly (`src/agent/graph.py`: `load_leads` node), since we already know structurally where the real leads live. "answer" and "draft" still go through hybrid retrieval since those genuinely are needle-in-haystack lookups.

**Process hygiene note**: lost real time to a stale backend process — a `Stop-Process ... -like '*api\\main.py*'` filter never matched (backslash-escaping through Bash → PowerShell quoting didn't produce the literal pattern needed), so "restarting" the server silently no-op'd and kept serving pre-fix code for several test rounds. Killing by exact PID (from `Get-CimInstance ... | Select ProcessId,CreationDate`) is the reliable way to confirm a process actually restarted — check the creation timestamp, don't trust a health-check 200 alone.

**Status**: backend (`/ask`, `/chat`) + frontend both run and verified correct via live browser interaction, not just API calls. Servers stopped after verification — not deployed anywhere yet.

**Next**: MCP server layer exposing this to Claude Code directly.

### Session 4 — 2026-07-05 — MCP server

**Added `mcp_server.py`**: FastMCP (official `mcp` Python SDK) stdio server exposing one tool, `ask_job_leads(query)`, which routes through the same LangGraph agent (answer/rank/draft). Not wired into `agentic-rust-mcp` — that's a different Rust stack built for unrelated automation stages (agency_pulse, content_check, data_vault, streaming); forcing this in would've meant a cross-language integration for no real benefit over a small dedicated Python server.

**Added `test_mcp_manual.py`**: connects as a real MCP client over stdio (`mcp.client.stdio.stdio_client` + `ClientSession`), not just a unit test of the tool function — verified `list_tools()` and `call_tool("ask_job_leads", ...)` both work correctly end-to-end, including a full 87-lead ranked table grounded entirely in real scraped data.

**To use from Claude Code**, add to `~/.claude.json` (or project `.mcp.json`):
```json
{
  "rag-system": {
    "command": "C:\\Repos\\rag-system\\venv313\\Scripts\\python.exe",
    "args": ["C:\\Repos\\rag-system\\mcp_server.py"]
  }
}
```
Not yet added to Chris's actual Claude Code config — build/verify only this session.

## Project Status Summary (as of 2026-07-05)

What started as a Phase-1 RAG query tool ("rag-system") is now "AI Job-Hunter Copilot": hybrid retrieval + reranking + Claude generation (Phase 1, verified working) → live job-hunter lead ingestion → LangGraph agent (answer/rank/draft intents) → FastAPI `/ask` + `/chat` → Next.js chat frontend → MCP server. All four layers built and verified end-to-end this session (curl, real browser, real MCP client) — a real bug was caught and fixed at each of the retrieval and agent layers along the way, not just happy-path demos.

**Not yet done**: deployment (still local-only, nothing pushed to Vercel/Fly), MCP config wiring into Claude Code's actual settings, GitHub push of any of this session's work, and the earlier-flagged README accuracy fix (hybrid_retriever is BM25+TF-IDF, not Chroma/dense embeddings as README's stack line claims).
