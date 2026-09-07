# Build Log — rag-system

RAG (Retrieval-Augmented Generation) system for employment and agent memory.

## Tech Stack

- **Languages**: Python, TypeScript
- **Frameworks/Libraries**: FastAPI, Next.js, React
- **Databases**: ChromaDB, Pinecone (optional cloud vector store)
- **Cloud/Hosting**: Fly.io
- **AI/ML**: LangGraph, MCP Protocol, Cohere (reranking), fastembed (local ONNX embeddings), Ragas (evaluation)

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
- [ ] **Deploy public frontend (Vercel)** — repo is private (confirmed 2026-08-17) and no frontend is live yet, only the raw Fly.io backend API. Needed before this can be shared as a link (e.g. to Gemini/Jim, or a recruiter) — right now there's nothing polished to point anyone at. Not urgent, still mid-build on the "Rolls-Royce RAG" feature roadmap (see 2026-08-17 sessions below) — do this once that settles.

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

## Session — 2026-08-16 (Acer, TIC 2) — Real hybrid retrieval, vector DB, citation verification, eval benchmark

**Root problem**: the previous "hybrid" retriever's dense leg was TF-IDF cosine similarity dressed up as semantic search — zero real embeddings, despite the README claiming Chroma/dense vectors. Reranking fell back to naive term-overlap when no Cohere key was set. Confirmed live: a paraphrased query with zero literal keyword overlap ("Which dog received workplace recognition?" vs. a doc about "Employee of the Month... golden retriever... Biscuit") retrieved and ranked correctly only after this fix; it failed before.

**Fixed**:
- Real local semantic embeddings (`fastembed`, ONNX, no torch/API key) + a real vector database (`chromadb`, persistent, embedded) as the actual dense leg of hybrid retrieval — `src/retrieval/vector_store.py` (new).
- Reranker (`src/reranking/cross_encoder_reranker.py`) now uses real embedding cosine similarity as its local fallback, not term overlap.
- `CorpusLoader.load_markdown`/`load_json` now recurse into subfolders (`rglob`, was `glob`) and capture `modified_at` per document.
- Recency weighting (exponential decay boost, capped +20%) and near-duplicate chunk collapsing (cosine >= 0.95) in `HybridRetriever.retrieve_hybrid`.
- Persistent Chroma storage with a content-hash cache check — a process restart on an unchanged corpus loads instantly instead of re-embedding everything (was ~14 min cold, confirmed via live timing; found and fixed a real crash along the way: Chroma rejects empty `{}` metadata dicts).
- Two fully isolated RAG stacks (`src/pipeline.py`'s new `build_rag_stack`/`RagStack`) — `personal` (real corpus) and `demo` (real public job postings pulled live from RemoteOK/Remotive's public APIs via `fetch_public_demo_data.py`, new). Live-verified isolation: the same personal-data question answered correctly on `/ask` and correctly returned "I don't have information on this" on `/demo/ask`.
- New `src/verification/` module: citation existence + embedding-similarity support check per `[Source: X]` claim, and a 3-state confidence model (`high_confidence`/`medium_confidence`/`insufficient_evidence`) derived from real signals (rerank score, source count, citation flags) — no second LLM call.
- New `eval_benchmark.py` + `/eval/run` endpoint: deterministic 5-question benchmark (no LLM judge dependency) reporting real retrieval-hit-rate, citation-support-rate, confidence distribution, latency.
- Generation backend routed through CLIProxyAPI's local free-tier model (`nemotron-nano`) since the real Anthropic key is out of credits (`config/settings.py` gained `anthropic_base_url`/`anthropic_model`, `.env` updated, not committed).
- Ingested 2 real vault notes (`career-ops.md`, `job-hunter.md`) via new `ingest_vault_notes.py`.
- Bumped `retrieval_top_k`/`rerank_top_k` (5/3 → 10/5) for the larger corpus.

**Step 3 (Scan)**: `vuln-hunter scan_diff` — 19 findings, all dependency-CVEs, **zero semgrep/code-logic findings**. New from this session: `chromadb` (PYSEC-2026-311) and `diskcache` (PYSEC-2026-2447, transitive via fastembed), no fixed version published for either yet — low practical risk given fully local/embedded usage, flagged for monitoring. Pre-existing, unrelated to this session: `ragas` CVE (dormant/unwired dependency) and 9 frontend CVEs (next.js/postcss/sharp/nanoid in `frontend/package-lock.json`, never touched this session).

**Simplification pass** (`ponytail-review`): found and fixed one real issue — identical 7-line cosine-similarity function copy-pasted across 3 files (`hybrid_retriever.py`, `cross_encoder_reranker.py`, the new `citation_checker.py`). Consolidated into one shared `cosine_similarity()` in `vector_store.py`.

**Step 4 (Test)**: all 6 pre-existing tests pass (`tests/test_bootstrap.py`, `tests/test_phase1b.py`, including the one exercising the modified reranker path) + 6 new tests added (`tests/test_verification.py`, covering citation support/hallucination-detection/confidence states) = 12/12 green.

**Not part of this diff**: `data/corpus/job-hunter-leads.json` has pre-existing uncommitted drift from job-hunter's own independent cron re-scoring leads — not touched this session, excluded from this commit, not a bug (job-hunter is working as designed; it's just a stale local snapshot in rag-system).

**Status**: working, scanned, tested, sign-off given by Chris. Not yet deployed (deliberately — Chris wants it fully built out first; one real deploy-risk flagged for later: the ~14 min cold-embed could exceed a hosting platform's boot-timeout window, worth a cheap smoke deploy before the final one). Not yet wired into Claude Code's MCP config. `agentic-rust-mcp` verification (separate project, started earlier this session) paused, not resumed yet.

## Session — 2026-08-17 (TIC 2) — public demo deploy attempt found and fixed a real ONNX OOM bug

**What broke**: while standing up the public `/demo/ask` deployment (Render, then Fly.io), the backend crash-looped on every real Linux host with `Non-zero status code returned while running Attention node ... Failed to allocate memory for requested buffer of size 3221225472` (exactly 3GB) during the demo-corpus embedding step. Never reproduced on Windows locally, repeatedly — masked by having enough memory headroom there, not a Windows-vs-Linux code difference.

**Root cause** (confirmed via `superpowers:systematic-debugging` + `start-to-finish`, not guessed): `model.embed(texts)` calls across the codebase (`vector_store.py`, `cross_encoder_reranker.py`, `citation_checker.py` — 4 call sites total) never passed an explicit `batch_size`. fastembed's default batch size pads every sequence in a batch to the batch's own max length, then runs the whole batch through ONNX Runtime's CPU attention kernel at once — no flash-attention on that execution provider, so memory scales as `batch_size × seq_len²`. The real 306-chunk/29-document demo corpus needed a single ~3GB buffer under the default batch size. Reproduced for real in WSL2 (a real Linux kernel, not a guess from Windows behavior) before touching any code.

**Fix**: one shared `embed_texts(model, texts)` helper added next to `get_shared_embedding_model()` in `vector_store.py`, passing `batch_size=8`. All 4 multi-text `.embed()` call sites switched to go through it instead of calling `.embed()` directly with no batch control (single-item `[query]` calls left as-is — already batch=1, already safe).

**Step 3 (Scan)**: `vuln-hunter scan_diff` — no findings.

**Step 4 (Test)**: all 14 existing tests pass (`tests/test_bootstrap.py`, `tests/test_phase1b.py`, `tests/test_verification.py` — the latter exercises the now-changed citation-checker embedding path directly). Real-environment verification beyond the test suite: reproduced the crash in WSL2 with the old code, then confirmed the fix succeeds on the same real demo corpus on the same real Linux kernel — peak RSS 669MB, well under any reasonable memory budget (was OOMing past 2GB before the fix).

**Also shipped this session, same public-deploy effort**: `PUBLIC_DEPLOYMENT` env-gated `/ask`/`/chat`/`/eval/run`/`/metrics` (404 when set, personal RAG stack + LangGraph agent never constructed — not just left unbootstrapped, so nothing to leak even if a route gate were ever bypassed); `NEXT_PUBLIC_DEMO_ONLY` frontend flag (Personal/Public Demo toggle replaced with a static badge on the public site, no dead tab); an isolated `rag-system-demo-proxy` (separate repo, CLIProxyAPI, its own dedicated OpenRouter key never shared with any other tool) now live on Render, verified end-to-end with a real Anthropic-format request; cross-pane IDE-mockup highlighting on the landing page hero, dark-theme consistency fix, orange CTA buttons matching the hero, README GIF banner replacing a static screenshot and then a generic capsule-render banner before that.

**Status**: root cause fixed, verified twice over (WSL2 + full test suite), signed off by Chris. Deploying to Fly.io now to confirm end-to-end on the actual target host, not just WSL2.

## Session — 2026-08-17 11:35 AM CDT (TIC 2) — redundant embedding recomputation fixed (real query latency was 3m53s on Fly)

**What broke**: a real `/demo/ask` query against the live Fly.io deployment took 3 minutes 53 seconds — confirmed not a Render-proxy or generation-call problem (that leg tested at 1.5s directly). Flagged as an open item at last session's close: "needs dedicated-CPU hosting or real profiling of the embed-call count."

**Root cause** (found by reading the actual call graph, not guessing): the same chunk content was being run through the ONNX embedding model 2-3 separate times per query. `HybridRetriever.retrieve_hybrid` already has every candidate's vector sitting in `VectorStore._embeddings` (that's how the chunks got into Chroma in the first place, and `get_embedding(index)` already existed to read it back) — but the document dicts handed downstream never carried that vector. `CrossEncoderReranker.rerank` (`src/reranking/cross_encoder_reranker.py:48`) re-embedded every retrieved document's full content from scratch. `verify_citations` (`src/verification/citation_checker.py:67`) then re-embedded the *same* chunks again — and did so once per citing claim, so a source cited twice paid for its own re-embedding twice within that one function call alone.

**Fix**: `retrieve_hybrid` now attaches `result["embedding"] = self.vector_store.get_embedding(index)` to each result. `CrossEncoderReranker.rerank` and `verify_citations` both reuse `document["embedding"]` when present and only fall back to a fresh `embed_texts()` call for documents that arrive without one (preserves correctness for `tests/test_verification.py`'s hand-built context dicts, which have no embedding field). `verify_citations` additionally now embeds each cited source's chunks at most once per call, not once per claim.

**Step 3 (Scan)**: `vuln-hunter scan_diff` — no findings. Also confirmed the new `embedding` field can't leak into the API response — `QueryResponse`/`CitationCheck` are typed Pydantic `response_model`s that only serialize their declared fields.

**Step 4 (Test)**: all 14 existing tests pass unmodified (`tests/test_bootstrap.py`, `tests/test_phase1b.py`, `tests/test_verification.py`).

**Redeployed and measured**: `flyctl deploy` to `rag-system-backend`, confirmed remote SHA matched before deploying (`b321d80`, via `gh api`). Two real `/demo/ask` queries against the live cold-started machine:
- "What remote software engineering roles are available and what do they pay?" — **1m19s**, correct grounded answer, citation verified (similarity 0.877).
- "Which companies are hiring for design roles?" — **59s**, correct grounded answer, citation verified (similarity 0.817).

Both real numbers, not estimates — down from last night's measured 3m53s (233s) baseline to ~60-80s, a ~66-75% reduction, with zero hosting-tier change. Cold-start-to-reachable itself still takes ~60-90s on top of that (Fly's proxy timing out faster than the app actually boots — see LEARNINGS.md), so a first-ever visitor after idle still waits close to 2 minutes total; a warm/second query is the ~60-80s figure alone.

**Status**: fixed, deployed, and verified with real measurements. Not yet fast enough to feel snappy to a cold visitor — next call is Chris's: ship as-is, or move to a dedicated-CPU host (Fly performance tier / Oracle Cloud free tier / VPS) for the remaining latency.

## Session — 2026-08-17 12:09 PM CDT (TIC 2) — "Rolls-Royce RAG" push: freshness flag (item 1 of 9)

Chris pulled the original ChatGPT-sourced "advanced RAG" list from the raw session transcript (an earlier memory summary had undercounted it at 12 items, missing 3 real ones) and wants the full remaining gap list built out, sequenced by dependency rather than all at once. Roadmap agreed via `superpowers:brainstorming` (bounded path): freshness flag → contradiction detection → 5-state confidence (rides on both) → fuller eval metrics → hierarchical retrieval → personalized retrieval → learning from failed searches → GraphRAG → knowledge-state agent (its own architectural spec when reached).

**Shipped this entry: freshness flag.** A citation's source can now be flagged `stale` if its `modified_at` is older than `STALE_THRESHOLD_DAYS` (90, matching `HybridRetriever.RECENCY_HALF_LIFE_DAYS` so the ranking boost and the stale flag agree on what "old" means). Distinct from the existing recency *ranking* boost — this is a flag surfaced to the caller, not just an internal score nudge. For the demo corpus (job postings), "stale" reads naturally as "this posting may no longer be open."

**Changed**: `src/verification/citation_checker.py` (`_is_stale` helper, `modified_at_by_source` threading, `stale` key on every citation record), `api/main.py` (`CitationRecord.stale: bool`).

**Step 3 (Scan)**: `vuln-hunter scan_diff` — no findings.

**Step 4 (Test, TDD)**: wrote 3 new tests first (`test_old_source_is_flagged_stale`, `test_recent_source_is_not_stale`, `test_missing_modified_at_is_not_stale`), confirmed all 3 failed with `KeyError: 'stale'` before implementing, then all pass after. Full suite: 17/17.

**Status**: done, scanned clean, tested (TDD), committed and pushed (`86181d2`, remote-verified via `gh api`).

## Session — 2026-08-17 12:27 PM CDT (TIC 2) — "Rolls-Royce RAG" item 2: contradiction detection

**Design decision**: embeddings can't detect contradiction — "OAuth is supported" and "OAuth was removed" sit close together in vector space because they're topically identical, so cosine similarity measures topic, not agreement. Went with generation-based detection instead: the LLM already reads every retrieved chunk to answer, so it's the right place to notice two sources disagree. Extended the system prompt with a rule to flag `[Conflict: description]` inline, parsed out the same way `[Source: X]` citations already are (`parse_conflicts()`, new function in `citation_checker.py`, exported from `src/verification`). Surfaced as `conflicts: List[str]` on `QueryResponse`.

**Demo corpus**: added a deliberately conflicting synthetic pair (two versions of one fictional "Contoso Robotics" posting, different remote policy/salary, ~180 days apart) per Chris's call — self-labeled as fabricated in the content itself, same precedent as `job-listings-index.md`'s existing "not real postings" disclosure, so the public demo has something real to click instead of a capability that only ever runs against the gated-off personal corpus.

**Two real bugs found while testing this locally (not guessed — reproduced, diagnosed, fixed):**
1. The first version of the synthetic pair was too textually similar (0.956 cosine similarity, template-with-swapped-facts) and got silently collapsed by the near-duplicate dedup feature shipped earlier this week (threshold 0.95) — the conflict never reached generation because only one of the two chunks survived retrieval. Fixed by rewriting both postings with genuinely distinct phrasing (0.934 similarity after rewrite, matching how real conflicting documents actually differ — not word-for-word templates).
2. `CorpusLoader.load_json()` (`src/ingestion/corpus_loader.py`) gave every record in a JSON file the same `source` value (the bare filename) — for a file holding 31 separate job postings, that collapsed all of them onto one citation identity. This broke item 1's freshness flag for the entire demo corpus, not just the new pair: `modified_at_by_source` took the max `modified_at` across every record sharing that source string, so an old record's staleness got masked by any newer record in the same file. Fixed at the root (`source: f"{filename}#{index}"`) rather than patched around in citation_checker, since every JSON-sourced record in both corpora was affected, not just this feature's two new ones.

**Step 3 (Scan)**: `vuln-hunter scan_diff` failed with a tool-config error (`llama-3.3-70b-versatile` model no longer accessible on vuln-hunter's backend — not a code issue). Fell back to direct semgrep (`p/python` + `p/security-audit`) per the New Repo Security Scan Rule fallback. One finding, `dynamic-urllib-use-detected` in `claude_generator.py:35` -- confirmed pre-existing via `git diff` (this diff only touched the system prompt string, nowhere near that line), LOW/LOW/LOW severity/impact/confidence, and the flagged "dynamic value" is an admin-configured base URL (`settings.anthropic_base_url`), not user input. Left as-is, out of scope for this diff.

**Step 4 (Test, TDD)**: wrote 3 new tests first (`parse_conflicts` — empty/single/multiple marker extraction), confirmed the import itself failed before implementing, then all pass. Full suite: 20/20.

**Real end-to-end verification**, not just unit tests — ran the actual demo stack locally against the real free-tier model (nemotron-nano via CLIProxyAPI) with the query "What is Contoso Robotics remote/onsite policy for the Senior Platform Engineer role? Is there any conflicting information?":
- Correctly identified the conflict, cited both postings by their now-distinct source IDs (`#29`, `#30`), and correctly named the July 2026 posting as superseding the January 2026 one.
- `parse_conflicts()` correctly extracted the flagged conflict text.
- Citations correctly differentiated staleness per posting: `#29` (Jan 2026, ~200 days old) → `stale: True`; `#30` (July 2026, ~20 days old) → `stale: False`.

**Status**: done, scanned (semgrep fallback), tested (TDD + real end-to-end run against the live free-tier model), demoable. `CorpusLoader` source-granularity fix benefits every JSON-sourced record in both corpora, not just this feature. Committed and pushed (`69d06da`, remote-verified).

## Session — 2026-08-17 12:38 PM CDT (TIC 2) — "Rolls-Royce RAG" item 3: 5-state confidence model

Wires items 1 and 2 into the confidence state, as planned when the roadmap was reordered (this couldn't come first — it needed both detectors to exist).

**Changed**: `src/verification/confidence.py` — `assess_confidence()` gained an optional `conflicts` parameter and two new return states: `conflicting_evidence` (any detected conflict) and `stale_evidence` (every citation for the answer is stale, and there's no conflict already claiming the state). Precedence: `insufficient_evidence` > `conflicting_evidence` > `stale_evidence` > citation-flagged `medium_confidence` > score/source-count-based high/medium. Removed the module's own ponytail comment claiming only 3 states, since it's no longer true. Wired the new `conflicts` argument through both real callers (`api/main.py`, `eval_benchmark.py`).

**Step 3 (Scan)**: semgrep fallback (vuln-hunter's backend still down on the same model-access error as item 2) — no findings.

**Step 4 (Test, TDD)**: 5 new tests written first and confirmed failing (2 `TypeError`/`AssertionError` before implementing), covering both new states plus precedence (conflict beats staleness, mixed staleness doesn't false-trigger). Full suite: 24/24.

**Real end-to-end verification**: re-ran the same live Contoso Robotics query against the real free-tier model — `assess_confidence` now correctly returns `conflicting_evidence` instead of the generic `medium_confidence` it would have returned before this change.

**Status**: done, scanned clean, tested (TDD + live verification), all 3 of the "dependency chain" items (freshness flag, contradiction detection, 5-state confidence) now complete and demoable together. Committed and pushed (`7739434`, remote-verified). Redeployed to Fly (batched, not per-item) and re-verified live against production: `rag-system-backend.fly.dev/demo/ask` on the same Contoso query now returns `confidence: "conflicting_evidence"` for real.

**Nuance found via the live test, not a bug in items 1-3**: the live answer's citations both show `supported: false` (similarity 0.45-0.52, just under `SUPPORT_THRESHOLD=0.55`) even though the answer is correctly grounded. Cause: the existing claim-splitter (`_split_claims`) breaks the answer into fragments around each `[Source: X]` marker, and a conflict-narration answer's fragments ("Answer: There is conflicting information...") don't closely match the full posting text they're compared against — a pre-existing citation-support scoring gap that conflict-narration answers expose, not something items 1-3 introduced. Logged, not fixed this session -- Chris's call pending on whether to tighten it now or later.

## Session — 2026-08-17 12:57 PM CDT (TIC 2) — "Rolls-Royce RAG" item 4: fuller eval metrics

Extends `eval_benchmark.py` with the cheap, no-new-dependency metrics from ChatGPT's original list, staying inside the project's already-documented "no second LLM judge" constraint (Ragas is vendored but deliberately unwired for the same reason). Context relevance/answer faithfulness stay out of scope — those genuinely need semantic judgment, not just structural signals.

**Real bug found and fixed while reading this file for item 4**: `confidence_distribution` hardcoded only 3 of the now-5 possible states (`high_confidence`/`medium_confidence`/`insufficient_evidence`) — any query landing in `conflicting_evidence`/`stale_evidence` (both shipped this session) was silently dropped from the report entirely, even though `total_queries` still counted it.

**Added**:
- `retrieval_precision` (per-query) / `avg_retrieval_precision` — fraction of retrieved chunks actually from the expected source, distinct from the existing binary `retrieval_hit` (a query that buries 1 relevant chunk among k-1 irrelevant ones still "hits" but scores low here).
- `hallucination_rate` — flagged-citation rate, the closest cheap proxy for hallucination without a second LLM call.
- `avg_input_tokens` / `avg_output_tokens` — real token counts, not estimated. Required extending `call_claude()` (`src/generation/claude_generator.py`) with an opt-in `return_usage` parameter (default `False`, so the 4 existing call sites in `src/agent/graph.py` are untouched) that returns `(text, usage)` instead of just text.

**Step 3 (Scan)**: semgrep fallback (vuln-hunter's backend still down) — no findings.

**Step 4 (Test)**: new `tests/test_claude_generator.py` (mocked `urllib.request.urlopen` — first mocked-network test in this repo; previous sessions avoided testing generation directly, relying on real end-to-end runs instead). Full suite: 26/26.

**Real end-to-end verification**: ran `eval_benchmark.py` against the real personal corpus and live free-tier model. Real measured numbers: retrieval_hit_rate 1.0, avg_retrieval_precision 0.36, citation_support_rate 0.8, hallucination_rate 0.2, avg_latency 11.11s, avg_input_tokens 1169.4, avg_output_tokens 349.6, confidence_distribution correctly showing 2 `stale_evidence` results this run (real old docs in the personal corpus, not a bug).

**Status**: done, scanned clean, tested, real numbers proven. Committed and pushed (`ac3c11f`, remote-verified).

## Session — 2026-08-17 01:23 PM CDT (TIC 2) — "Rolls-Royce RAG" item 5: hierarchical retrieval

**Scope call made explicit before building**: ChatGPT's original description was `Collection → Document → Chapter → Section → Paragraph → Sentence`. This corpus's docs (career-ops.md, job-hunter.md, etc.) aren't multi-chapter books, so a 6-level hierarchy would be manufactured complexity with nothing real to demonstrate. Built the version that matches what the corpus actually looks like: two-stage `Collection → Document → Chunk` -- rank at the document level first (best chunk per source), then only let chunks from the top-ranked documents compete for the final chunk-level cut, instead of ranking every chunk flat across the whole corpus regardless of source.

**Changed**: `src/retrieval/hybrid_retriever.py` -- new `TOP_N_DOCUMENTS = 3` constant and `_restrict_to_top_documents()`, called between the existing RRF fusion and the dedup step. Widens past 3 documents automatically if there aren't enough chunks among them to fill `effective_top_k` -- the hierarchy narrows the field, it's not allowed to starve it.

**Step 3 (Scan)**: semgrep fallback -- no findings.

**Step 4 (Test)**: one new deterministic unit test calling `_restrict_to_top_documents` directly with hand-controlled indices/scores/sources (BM25/embedding scores aren't reliably hand-craftable against real text for this kind of scenario) -- proves a document's own second-best chunk (score 0.4) correctly beats an isolated single chunk from an unrelated document (score 0.5) once document-level ranking is applied, even though the isolated chunk scores higher on raw score alone. Full suite: 27/27.

**Real end-to-end verification, A/B on the actual personal corpus** -- monkeypatched `TOP_N_DOCUMENTS` to a large number to get the pre-change flat-ranking behavior for direct comparison against the same query on the same index:
- WITH hierarchy: `mcp-protocol.md, job-hunter.md, superintendent-mcp.md, job-hunter.md, job-hunter.md`
- WITHOUT hierarchy (flat): `mcp-protocol.md, job-hunter.md, superintendent-mcp.md, chris-background-and-skills.md, job-hunter.md`
- Real, confirmed difference: flat ranking lets a 4th document's isolated chunk crowd in; hierarchical ranking gives that slot to another chunk from an already-established top document instead.

**Status**: done, scanned clean, tested (isolated unit test + real A/B on live corpus), demoable with real before/after. Committed and pushed (`cc64f84`, remote-verified).

## Session — 2026-08-17 01:35 PM CDT (TIC 2) — "Rolls-Royce RAG" item 6: personalized retrieval

**Scope decided with Chris before building** -- this item was flagged as weakest-fit when the roadmap was first scoped. Two real options: (a) a hand-edited list of Chris's current active-focus topics, boosting matching content -- same mechanism as the existing recency/authority multipliers, just pointed at what he says matters right now; (b) per-request context from the API caller. Went with (a) -- (b) would ship as plumbing with no real caller, since no frontend field exists to set it yet.

**Changed**: `config/settings.py` -- new `active_focus_topics: str` (comma-separated, hand-edited by design, not JSON -- meant to be tweaked as priorities shift, not redeployed), default `"job search,rag-system"` (Chris's real current focus). `src/retrieval/hybrid_retriever.py` -- new `PERSONALIZATION_BOOST = 1.15` constant and `_personalization_multiplier()`, a keyword match against source+content (case-insensitive), applied alongside the existing recency/authority multipliers. `src/pipeline.py`/`api/main.py` -- threaded through `build_rag_stack`, applied only to the personal stack; the public demo stack never receives it, since boosting toward Chris's own focus makes no sense for a random visitor querying public job postings.

**Step 3 (Scan)**: semgrep fallback -- no findings.

**Step 4 (Test, TDD)**: 3 new isolated unit tests (boost applies to matching content, no-op when no topics configured, case-insensitive matching). Full suite: 30/30.

**Real end-to-end verification, A/B on the actual personal corpus** -- same query, same index, only difference is `active_focus_topics`:
- WITHOUT: `job-hunter-leads.json#24` (0.0355) ranks #1, `vault/job-hunter.md` (0.0337) ranks #3
- WITH `active_focus_topics=["job search"]`: `vault/job-hunter.md` boosted to 0.0387, takes #1, displacing what would have ranked first

**Status**: done, scanned clean, tested, real measured ranking shift proven. Committed and pushed (`683391f`, remote-verified).

## Session — 2026-08-17 01:42 PM CDT (TIC 2) — "Rolls-Royce RAG" item 7: learning from failed searches

**Design decision**: ChatGPT's original description assumes a human follow-up signal (a user keeps re-asking until the right document surfaces). This system has no UI for that kind of explicit feedback. But the sufficiency-retry mechanism (shipped earlier this session) already computes the honest equivalent: a query that came back `insufficient_evidence` on the first pass, then resolved on the widened retry, IS a real "first attempt missed, wider one found it" signal -- reused it instead of inventing a fake one.

**Added**: `src/retrieval/feedback_store.py` (new module) -- `FeedbackStore`, a flat JSON-backed log of `(query, resolved_sources)` pairs from real retry outcomes, matched against new queries via embedding cosine similarity (threshold 0.85, reusing the same embedding infra as the rest of retrieval -- no new model, no new dependency). `src/retrieval/hybrid_retriever.py` -- new `FEEDBACK_BOOST = 1.1` multiplier, applied alongside the existing recency/authority/personalization multipliers when a chunk's source was previously found to resolve a similar failed query. `src/pipeline.py`/`api/main.py` -- threaded through `build_rag_stack` (new `feedback_store_path` param), wired only into the personal stack (the public demo stays stateless -- anonymous one-off visitors, no reason to persist or share learned state across sessions). Recording happens in `_ask`'s existing retry block, right where a retry's success is already detected.

**Step 3 (Scan)**: semgrep fallback -- no findings.

**Step 4 (Test, TDD)**: new `tests/test_feedback_store.py`, 5 tests covering empty-store behavior, real similarity matching (via real embeddings, not mocked), dissimilarity rejection, cross-instance persistence, and the no-sources no-op case. Full suite: 35/35.

**Real end-to-end verification** against the actual personal corpus -- not simulated: indexed the real corpus, ran a real query, recorded a resolution the way the retry path actually would, re-ran the same query on the same retriever instance:
- BEFORE: `chris-background-and-skills.md` doesn't make the top-5 at all for "What resume personas does job-hunter use?"
- AFTER recording that a past retry resolved this exact query via that source: it's boosted in (0.0359, vs. would-be #5's 0.0334), genuinely changing the returned result set, not just internal scores.

**Status**: done, scanned clean, tested (TDD + real end-to-end proof), demoable. Committed and pushed (`01d92fe`, remote-verified).

## Session — 2026-08-17 01:50 PM CDT (TIC 2) — "Rolls-Royce RAG" item 8: GraphRAG

**Scope call made explicit before building**: full GraphRAG (LLM-extracted entities/relationships, a real graph database, multi-hop traversal) would be real over-engineering for a ~10-document corpus -- this was the item flagged hardest in the original scoping ("real effort, no clear near-term payoff"). Checked the actual corpus first rather than guess: grepped all personal-corpus documents for cross-references to known project names, and found real structure -- `rag-system`, `vuln-hunter`, `agentic-rust-mcp`, `omni-console`, `job-hunter`, `career-ops`, and `albatross` genuinely get mentioned across multiple documents. Built the lightweight version that matches what's actually there: a bipartite document<->entity graph, not a full knowledge-graph pipeline.

**Added**: `src/retrieval/knowledge_graph.py` (new module) -- `KnowledgeGraph`, indexed automatically inside `HybridRetriever.index_documents()` (no external config/wiring needed, unlike the feedback store -- this has no persistence or per-request state, so it's fully self-contained). `sources_connected_to_query()` returns every document connected via a shared entity to whatever the query mentions. New `GRAPH_BOOST = 1.1` multiplier applied alongside the existing recency/authority/personalization/feedback multipliers -- a document topically connected through the graph gets boosted even if it scores poorly on raw text similarity for the literal query.

**Step 3 (Scan)**: semgrep fallback -- no findings.

**Step 4 (Test, TDD)**: new `tests/test_knowledge_graph.py`, 4 tests (entity-to-document connection, different entities return different documents, no-known-entity returns empty, reindexing replaces the graph cleanly). Full suite: 39/39.

**Real end-to-end verification, A/B on the actual personal corpus** -- found a genuinely clean before/after (the first query tried didn't move the needle, since every top-scoring doc already shared the query's entity; retried with a narrower query to find a real boundary effect):
- Query: "Tell me about vuln-hunter and how it fits into the overall project portfolio", top_k=4
- WITHOUT graph boost: `career-ops.md` ranks #1 (0.0354) -- a document NOT actually graph-connected to "vuln-hunter"
- WITH graph boost: `job-hunter.md` (the real graph-connected document, per `entity_to_sources["vuln-hunter"] == {"vault/job-hunter.md"}`) sweeps all 4 slots, displacing `career-ops.md` entirely

**Status**: done, scanned clean, tested (TDD + real A/B with a genuine ranking-boundary change), demoable. Committed and pushed (`a246731`, remote-verified).

## Session — 2026-08-17 02:08 PM CDT (TIC 2) — "Rolls-Royce RAG" item 9 (final): the knowledge-state agent

**Scoped via a real `superpowers:brainstorming` pass first** (architectural classification, three clarifying questions, all resolved toward the lighter option) rather than building straight from the original ChatGPT description. The three forks and what Chris picked:
1. "Search the web" -- scoped OUT of v1. No web-search capability exists in this system; adding one is a real new integration, not this feature's job.
2. "Ask the user" -- the agent returns a distinct `action: "clarify"` + `clarifying_question` field instead of a fabricated answer. No new session/conversation-state layer -- /ask and /demo/ask stay stateless; threading a follow-up back in is the caller's job, same as any chatbot UI.
3. "Knowledge state" -- computed fresh per query, not a persisted cross-session topic tracker. The insight that collapsed this item's scope: the 5-state confidence model (item 3) already **is** the knowledge-state classification. The only genuinely missing piece was an agent that **acts** on that state instead of only reporting it.

Once scoped this way, item 9 -- originally flagged as "the biggest, its own architectural spec" -- turned out to be small enough that a written spec doc would have been disproportionate ceremony. Said so plainly to Chris rather than following the heavier process for its own sake; he agreed to build it the same way as items 1-8.

**Added**: `src/verification/confidence.py` -- `decide_action(confidence, retried)` (still `insufficient_evidence` after a genuine widened retry -> `"clarify"`; every other state, including conflicting/stale, -> `"answer"`, since those are real gradeable answers, not nothing-to-say) and `build_clarifying_question(context)` (names the actual closest-matching sources found, no second LLM call). `api/main.py` -- `QueryResponse` gains `action`/`clarifying_question`; `_ask` now tracks which context (narrow or widened) was actually used, so the clarifying question is grounded in the real search, not the stale narrow one. Applies to both stacks -- this is a general answer-quality behavior, not something demo visitors should be denied.

**Step 3 (Scan)**: semgrep fallback -- no findings.

**Step 4 (Test, TDD)**: 6 new tests (clarify-after-retry, no-premature-clarify, high-confidence answers, conflicting-evidence still answers, clarifying question names real sources, empty-context generic fallback). Full suite: 45/45.

**Real end-to-end verification** against the live demo corpus and free-tier model, both branches:
- Genuinely unanswerable query ("What is the capital of France...") -- confirmed `insufficient_evidence` on both the first pass AND the widened retry, correctly returns `action: "clarify"` with a real clarifying question naming the actual (irrelevant) closest sources found.
- Normal answerable query -- confirmed `action: "answer"`, unchanged behavior.

**Status**: done, scanned clean, tested (TDD + real end-to-end on both branches), demoable. **All 9 of 9 "Rolls-Royce RAG" roadmap items now complete.** Not yet committed or redeployed.

## Session — 2026-08-17 10:15 PM CDT (TIC 2) — Fly.io cold-start bug: the demo backend could never actually finish booting

**The bug Chris reported**: the public "Live Demo" backend (`rag-system-backend.fly.dev`) showed as "not deployed" when visited.

**Root cause, found via `fly logs` not guessed**: `fly.toml` had `auto_stop_machines = "stop"` with `min_machines_running = 0` (scale-to-zero). Two compounding problems:
1. No persistent Fly volume was attached, so the demo corpus's Chroma index (which the code already has a content-hash cache for -- `VectorStore.index()` in `src/retrieval/vector_store.py` -- specifically to skip re-embedding on an unchanged corpus) got wiped every time the machine's ephemeral disk reset on a stop/start cycle. Every cold start paid the full re-embed cost from scratch.
2. Worse, genuinely fatal: Fly's own idle-detector doesn't check whether the app has actually become healthy before deciding a machine has "excess capacity" -- confirmed in the logs at `02:21:12`, it auto-stopped the machine **while it was still mid-boot**, killing the index build before it could ever complete. With `min_machines_running: 0`, a corpus expensive enough to boot slower than Fly's idle window creates a real race the app can never win on its own.

**Fix**: two `fly.toml` changes.
- `[[mounts]] source = "rag_cache" destination = "/app/data/.chroma_cache"` -- a 1GB persistent volume so the existing cache-hit logic actually gets to work across restarts, not just within a single machine's uptime.
- `min_machines_running = 0` -> `1` -- removes the boot-kill race entirely; the app is never mid-boot when Fly's idle-detector runs. Also scaled the app down from 2 machines to 1 (`fly scale count 1`) since scale-to-zero's redundancy rationale no longer applied and 2 cold machines were compounding CPU contention on the shared-cpu-1x tier during the rebuild.

**Ruled out first**: tried `auto_stop_machines = "suspend"` instead of `"stop"`, reasoning it would skip the re-embed entirely by pausing rather than destroying the VM. Made things measurably worse -- confirmed live: after a manual suspend, resume attempts failed outright ("instance refused connection" repeatedly, then "could not find a good candidate within 40 attempts", ending in a real 503) instead of the slower-but-working cold boot. uvicorn's sockets don't survive Fly's VM suspend/resume cleanly for this app. Reverted immediately; not used in the shipped fix.

**Verified live, twice**:
- First boot after the volume was created (necessarily uncached -- a fresh empty volume): eventually completed and served a real 200.
- Manual `fly machine restart` on the fixed config: **11.9s** to a real 200 `{"status":"ok","documents":31,"chunks":308}` -- confirms the persisted cache is actually being hit now, not just present.

**Step 3 (Scan)**: vuln-hunter's backend was hung on the same dead-model-reference issue documented earlier tonight (`llama-3.3-70b-versatile` no longer accessible) -- both `scan_diff` and a separate `scan_repo` (unrelated repo, same session) stalled indefinitely on the AI-triage step and had to be killed. Fell back to direct semgrep per the New Repo Security Scan Rule: `semgrep scan --config auto --config p/secrets fly.toml` -- 0 findings (expected; this is infra config, no secrets, no app code touched).

**Step 4 (Test)**: no app code changed, so no new tests needed. Full existing suite re-run to confirm nothing broke: 45/45 pass.

**Status**: fixed, scanned clean, tests pass, verified live twice (uncached first boot + cached fast restart). Committed and pushed.

## Session — 2026-09-04 (2026-09-04, ~2:45 AM CDT, TIC 1) — Fly.io backend DISENGAGED (cost control)

Chris was billed ~$2 for the first 3-4 days of Sept. A prior session's attempt to stop the Fly machines used `fly machine stop`, which `min_machines_running: 1` reverts within seconds (see vault `reference-fly-min-machines-running-overrides-manual-stop`). `rag-system-backend` had quietly come back "started" (2 GB machine, region iad). Shut down properly this session.

**What was done on Fly.io:**
- `fly scale count 0 --app rag-system-backend` → machine `e82d1e63b24328` **destroyed**. App now `suspended`. Zero compute billing.
- Edited this repo's `fly.toml`: `auto_start_machines` `true`→`false`, `min_machines_running` `1`→`0` — so a future `fly deploy` doesn't silently re-pin an always-on machine.
- **Volume KEPT:** `rag_cache` (`vol_4ql3x02g7y7eg9wr`, 1 GB, region iad) — still attached, holds the ChromaDB cache at `/app/data/.chroma_cache`. ~$0.15/mo. NOT destroyed — no progress lost, and the cache regenerates anyway.
- No CI/auto-deploy exists for this app (last deploy was manual, v12 on 2026-08-18). Nothing on Fly's side can restart it now — only a manual `fly deploy`.

**Plan:** rag-system is being migrated to the Oracle A1 VPS (Ubuntu 24.04, `64.181.205.204`) under Coolify to drop Fly entirely. This disengage is the interim step.

**To turn the Fly backend back ON:**
1. `cd C:\Repos\rag-system`
2. (optional) revert the two `fly.toml` flags to `true` / `1` for always-on.
3. `fly deploy` — Fly recreates the machine and reattaches `rag_cache` at `/app/data/.chroma_cache` automatically.
4. Verify: `fly status --app rag-system-backend`, `fly logs --app rag-system-backend`, hit the health endpoint on port 8080.

## Session — 2026-09-04 (~4:00 AM CDT, TIC 1) — generation no longer hard-depends on ANTHROPIC_API_KEY

**What broke:** `ClaudeGenerator` / `call_claude()` raised `RuntimeError("ANTHROPIC_API_KEY is required")` if that one env var was unset. The OpenRouter→Gemini→Mistral fallback chain (added 2026-08-19 after the Anthropic-credit blowout) was only reachable *inside* the `except HTTPError` handler — so with no Anthropic key at all, you never got there. Egg, one basket: rag-system on the Oracle VPS couldn't do generation on free keys.

**Root cause:** two unconditional key gates that ran before any fallback logic — `call_claude()` line ~131 and `ClaudeGenerator.generate()` line ~178.

**Changed** (`src/generation/claude_generator.py`):
- New `_fallback_generate(system_prompt, user_message, max_tokens, last_error=None)` — the provider-fallback loop extracted out of the `except` block; raises the last provider error if all fail or none is configured.
- New `_llm_provider_configured()` — True if `ANTHROPIC_API_KEY` **or** any of `OPENROUTER_API_KEY` / `GEMINI_API_KEY` / `MISTRAL_API_KEY` is set.
- No Anthropic key → `call_claude()` goes straight to `_fallback_generate()` instead of raising.
- Added `except error.URLError` → network-unreachable Anthropic (DNS/refused/timeout) also falls back, same as a 5xx.
- `generate()` gate: `if not self.api_key` → `if not _llm_provider_configured()`.
- Removed the now-dead `self.api_key` attribute (OCR finding).

**Scan (step 3):** semgrep (`p/python`, `p/security-audit`, `p/secrets`, `p/command-injection`) — 2 findings, both `dynamic-urllib-use-detected` on pre-existing `request.urlopen` lines (76, 156) NOT touched by this diff; URLs are hardcoded provider endpoints + the `anthropic_base_url` config value, no attacker-controlled path to `file://`. Not in scope, not real. vuln-hunter `scan_diff` was attempted but its background fork returned empty (0 tool calls) — semgrep is the New-Repo-Security-Scan-Rule fallback and covered it. OCR (delegate mode): 1 Medium (dead `self.api_key`), fixed; no High.

**Test (step 4):** full `pytest tests/` — **49 passed** (was 45; +4 new in `tests/test_claude_generator.py`: no-key→fallback, no-keys→helpful error, Anthropic-5xx→fallback, Anthropic-unreachable→fallback). `python -m ast` parse clean.

**Status: fix committed + pushed to `main`. Live activation pending** — the deployed Coolify container needs a fallback key (`OPENROUTER_API_KEY` / `GEMINI_API_KEY` / `MISTRAL_API_KEY`) set as an env var + a redeploy for `/ask` to actually generate; retrieval already works without it.

## Session — 2026-09-04 (~11:20 AM CDT, TIC 1) — generation now actually routed through CLIProxyAPI, not just capable of it

**Context:** the 2026-09-04 4:00 AM entry above made generation resilient to a missing `ANTHROPIC_API_KEY` (fallback chain to OpenRouter/Gemini/Mistral/Agnes direct keys). That fallback chain was live on the Coolify deployment, using `AGNES_API_KEY` directly against Agnes AI's own endpoint — no pooled backup if that one key ever runs dry.

**What changed:** `settings.py` already exposed `anthropic_base_url` / `anthropic_api_key` / `anthropic_model` (read from `ANTHROPIC_BASE_URL` / `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL`), and `claude_generator.py`'s primary path already used them — this was tested successfully once before (see the CLIProxyAPI local/`nemotron-nano` note referenced in this repo's history) but the env vars never carried over to the Coolify VPS deployment, so the live app fell straight to the direct-Agnes fallback path with zero code awareness of CLIProxyAPI.

**No code changes needed.** Set three env vars on the live Coolify app (`qriioeh1dklazkiff7r5rsrm`):
- `ANTHROPIC_BASE_URL=http://cliproxyapi:8317/v1/messages` (CLIProxyAPI's second/VPS instance, same host, joined to Coolify's shared `coolify` Docker network for name resolution — see `CLIProxyAPI/BUILDLOG.md` same date)
- `ANTHROPIC_API_KEY=clip-5989e3d7009600139475b41b46a1a079` (CLIProxyAPI's own inbound key)
- `ANTHROPIC_MODEL=agnes-ai-flash` (the model alias, not a raw provider name — CLIProxyAPI resolves it)

Names are misleading now that Anthropic isn't actually involved (`ANTHROPIC_*` is legacy naming from when this path only ever called real Anthropic) — functionally it's just "base URL + bearer key + model," pointed at CLIProxyAPI instead.

**Real gotcha hit during this:** `POST /api/v1/applications/{uuid}/restart` (Coolify) does **not** re-inject updated environment variables into a running container — confirmed directly: container `StartedAt` didn't change and `docker exec ... env` showed zero `ANTHROPIC_*` vars after a "successful" restart. Had to use `POST /api/v1/applications/{uuid}/start` instead (`action_deploy`, a real rebuild/recreate), which correctly picked up the new env vars. `/restart` vs `/start` is not obvious from Coolify's own naming — worth remembering for any future env var change on this or any other Coolify Application resource.

**Verified end-to-end, not assumed:** confirmed the new container's actual env vars via `docker exec`, then a real `/ask` request (`"What is a RAG system?"`) returned a real coherent answer, cross-checked against CLIProxyAPI's own container logs which independently show the matching inbound request: `POST /v1/messages` → `200` → `2.355s`. Both sides agree.

**Why this matters:** `AGNES_API_KEY` is now redundant as rag-system's own direct env var (still set, unused by this path) — the actual live path is CLIProxyAPI's `agnes-ai` provider pool, which has multiple keys already (see `CLIProxyAPI/config.yaml`, `agnes-ai` block) plus 27 other providers CLIProxyAPI can fail over to if Agnes itself goes down, versus the old single-key direct dependency.

**Commit status:** no code changes, nothing to commit — this was entirely environment/infrastructure configuration on the live Coolify app. This entry is the durable record.

## Session - 2026-09-07 08:10 AM CDT (TIC 1) - Added a thin CLI adapter (`cli.py`) so the herdr roster can drive this RAG system without the MCP server being wired into a Claude config

**What was built:** `cli.py` at repo root, an argparse adapter (matches `query_local.py` and the ingest scripts, which all use argparse). No retrieval / ranking / generation logic is reimplemented: each subcommand calls code that already exists.

- `ask <question> [--json]`: reuses `mcp_server.py`'s already-built LangGraph agent. Importing `mcp_server` bootstraps the corpus and builds the agent exactly as the MCP tool does; the CLI then calls the same `agent.invoke({...})` that `ask_job_leads` calls. `--json` emits `{query, intent, answer, sources}`.
- `status [--json]`: calls `query_local.build_pipeline()` to bootstrap the local corpus, then reports `pipeline_state` counts (documents, chunks, distinct source files) plus effective settings (corpus path, deployment env, whether the Anthropic / Cohere keys are set). No LLM key needed (embedding + rerank are local).
- `ingest leads [--min-score N] [--source PATH]` and `ingest vault`: spawn `ingest_job_hunter_leads.py` / `ingest_vault_notes.py`, passing their existing flags through.

**Files changed:** `cli.py` (new), `BUILDLOG.md`.

**What the test run showed:**
- `--help` for the top parser and every subcommand / sub-subcommand: clean.
- `status` and `status --json`: bootstrapped the real local corpus and reported `ready=True, documents=119, chunks=165` across 9 distinct source files.
- `ingest leads --min-score 80`: ran the real script, wrote 76 leads to `data/corpus/job-hunter-leads.json` (test's regenerated copy was restored afterward).
- `ingest vault`: ran the real script, copied the two curated career notes into `data/corpus/vault/` (the one refreshed tracked file was reverted after the test).
- `ask "..." --json`: wiring verified end-to-end. The corpus bootstrapped, the agent built, and `agent.invoke` ran into `src/agent/graph.classify_intent` -> `call_claude`, which failed at the LLM call with `invalid_request_error: unknown provider for model nemotron-nano`. That is this repo's local `.env` (`ANTHROPIC_MODEL` / `ANTHROPIC_BASE_URL` pointed at a model alias the local CLIProxyAPI route does not resolve; the live Coolify app uses `agnes-ai-flash`), not a CLI defect. Per the task, `ask`'s arg parsing + adapter wiring were verified; a real generated answer needs a working LLM endpoint/model config.

**Status:** built and tested locally. NOT committed, NOT pushed, left in the working tree per the task instruction.
