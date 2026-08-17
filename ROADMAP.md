# Roadmap — v2 ("Best RAG System Out There")

Source: Chris pasted a two-pass ChatGPT research report (2026-08-17, after the 9-item "Rolls-Royce
RAG" roadmap shipped) benchmarking commercial platforms (Azure AI Search, Bedrock Knowledge Bases,
Vertex AI RAG Engine, OpenAI Vector Stores, Pinecone, Elastic, Databricks, Weaviate, LlamaIndex,
Cohere) plus recent OSS/research (GraphRAG, LightRAG, GRADRAG) against what we'd already built.
Verdict: not missing an obvious category, but real gaps exist. Chris's direction: build all of it,
no time constraint — "I want to have the best rag system out there."

**This is next-session work.** The 9-item roadmap (BUILDLOG.md, 2026-08-17) is done, deployed, and
verified. This file is the mapping + build order for what comes after it.

---

## Already built (verified against real code, not assumed)

| Capability | Where | Real status |
|---|---|---|
| Vector search | `src/retrieval/vector_store.py` | fastembed (local ONNX) + persistent Chroma |
| Keyword/BM25 | `src/retrieval/hybrid_retriever.py::_bm25_score` | hand-rolled BM25 |
| Hybrid retrieval (RRF fusion) | `hybrid_retriever.py::retrieve_hybrid` | BM25 + dense, reciprocal rank fusion |
| Reranking | `src/reranking/cross_encoder_reranker.py` | Cohere if keyed, else local embedding-similarity fallback |
| Citations | `src/verification/citation_checker.py` | existence + semantic-support check per claim, not just cited |
| Citation verification | same | per-citation `supported`/`similarity` score |
| Retrieval sufficiency detection | `src/verification/confidence.py` | `insufficient_evidence` state |
| Automatic re-retrieval | `api/main.py::_ask` | one widened retry on insufficient evidence |
| Temporal reasoning / knowledge freshness | `hybrid_retriever.py` (ranking boost) + `citation_checker.py` (`stale` flag) | two distinct signals, both real |
| Source authority weighting | `hybrid_retriever.py::_authority_multiplier` | hand-curated discount set |
| Contradiction detection | `citation_checker.py::parse_conflicts` + `claude_generator.py` prompt | LLM-flagged, not embedding-based (embeddings can't tell agreement from disagreement) |
| Knowledge-state awareness | `confidence.py::assess_confidence` | 5 states: high/medium/insufficient/**conflicting**/**stale** — matches their proposed KNOWN/UNCERTAIN/CONFLICTING/STALE/UNKNOWN taxonomy closely |
| Self-improving / learning from failed retrieval | `src/retrieval/feedback_store.py` | persists (query, resolved_sources) from real retry outcomes, boosts similar future queries |
| Knowledge-graph retrieval (optional mode) | `src/retrieval/knowledge_graph.py` | lightweight document-entity graph, boost-only — **not** a parallel graph-search mode alongside vector/keyword (see Phase 4) |
| Evaluation | `eval_benchmark.py` | retrieval_hit_rate, avg_retrieval_precision, citation_support_rate, hallucination_rate, confidence_distribution, avg_latency, avg_input/output_tokens |
| Basic cost tracking | same | real token counts (not estimated), no latency-per-stage breakdown yet |
| Agentic decision layer | `confidence.py::decide_action` | acts on confidence state (answer vs. clarify) instead of only reporting it |
| Hierarchical (doc-then-chunk) retrieval | `hybrid_retriever.py::_restrict_to_top_documents` | `Collection -> Document -> Chunk`, not their proposed multi-hop graph traversal |
| Personalized retrieval | `hybrid_retriever.py::_personalization_multiplier` | not in their list explicitly, but real and shipped |

**Chris's read from the original research was right: we weren't missing an obvious category.** The
gaps below are real, but they're refinements and net-new capabilities, not "we built the wrong
thing."

---

## Partially built — needs real work, not a rewrite

| Capability | What exists today | What's missing |
|---|---|---|
| Source provenance | every chunk carries `source` (filename#index) | no page/line/section-level provenance within a document |
| Metadata filtering | documents carry rich metadata (`modified_at`, `company`, `synthetic`, `source`) | no query-time filter API — can't ask "search X, but only current revision" |
| Cost as a metric | real token counts in eval_benchmark | no per-stage latency breakdown (retrieval vs. rerank vs. LLM), no dollar-cost estimate |
| Failure classification | 5-state confidence model IS a coarse taxonomy | not as granular as their proposed 8-category `RETRIEVAL_FAILURE` enum (no distinction between "ambiguous question" vs. "query formulation failure" vs. "unauthorized evidence" etc.) |
| Incremental knowledge maintenance | content-hash cache-skip avoids re-embedding an *unchanged* corpus | any change re-embeds the *whole* corpus from scratch — no selective add/update/delete (already flagged as a known ceiling in `vector_store.py`'s own ponytail comment) |
| Backward feedback loop | `feedback_store.py` boosts future retrieval from retry outcomes | forward-only; not GRADRAG's evaluator-critiques-and-rewrites-upstream-components loop |
| Retriever-vs-LLM isolation in eval | retrieval_hit_rate/precision reported separately from citation_support_rate | not a fully isolated scoring framework (can't yet say "retriever bad, LLM good" vs. the reverse with confidence) |

---

## Not built at all — real net-new work

Organized by the research's own Phase 1-6 structure, mapped to what's actually missing from *our*
codebase (not a generic checklist):

### Phase 2 — Retrieval quality
- [ ] **Query rewriting / multi-query expansion** — no query expansion exists; one query in, one query out
- [ ] **Query routing / query planner** — retrieval always runs the full multiplier chain (hybrid + hierarchical + graph + personalization + feedback) uniformly; no query-type classification that picks a strategy
- [ ] **Context compression** — full reranked chunks go straight to the LLM; no redundancy/irrelevance trimming before generation

### Phase 3 — Trust (mostly done, real gaps noted above)
- [ ] Finer-grained failure classification (8-category taxonomy vs. our 5-state model)
- [ ] Page/section-level provenance

### Phase 4 — Advanced retrieval
- [ ] **True multi-hop retrieval** — hierarchical retrieval (doc-then-chunk) is related but isn't query decomposition across multiple retrieval steps
- [ ] **Graph retrieval as a parallel search mode** — today's `KnowledgeGraph` only boosts existing hybrid results; the research describes a genuine third retrieval path (vector / keyword / graph, fused) — bigger lift
- [ ] **Structured data / SQL retrieval** — no structured-data connector at all
- [ ] **Multimodal retrieval** (images, tables-as-tables, code blocks, formulas) — corpus is text-only today
- [ ] **Table-specific representation** — tables get flattened into prose chunks like everything else, losing row/column relationships

### Phase 5 — Self-improvement
- [ ] **Retrieval caching** (semantic cache, evidence-aware invalidation on source change — not a dumb TTL)
- [ ] **Cost/latency optimization via model routing** — one model does everything today (query classification, generation, verification); no cheap-model-for-cheap-steps split
- [ ] **Real benchmark mode**: basic-RAG-vs-ours A/B harness across 100-200 questions (today's `eval_benchmark.py` has 5 hand-curated questions, single-system, no comparison baseline)
- [ ] **Multi-document / cross-document reasoning as an explicit benchmark category** (single-hop vs. multi-hop vs. cross-document vs. global, scored separately)

### Phase 6 — Security / production
- [ ] **Permission-aware retrieval** — no auth/RBAC/document-level ACLs at all. Currently binary: personal corpus (unauthenticated, but never public) vs. demo corpus (fully public). No in-between "user can see docs A/B but not C" model
- [ ] **Tenant isolation** — single-tenant today
- [ ] **Audit logging** — no query/access log
- [ ] **Real observability** (live tracing/monitoring, not just point-in-time `eval_benchmark.py` runs)

---

## What NOT to build reflexively

The research itself flagged this, and it's worth keeping: **don't make GraphRAG (or multimodal)
mandatory just because it's on the list.** Recent research they cited found graph retrieval isn't
universally better and can even flood the context window depending on corpus/query type. The
right move once query routing exists (Phase 2) is to let the router experimentally decide *when*
graph retrieval helps for *this* corpus, rather than assuming it always does — same spirit as how
items 5 and 8 in the original roadmap were already scoped down from their idealized versions to
what this corpus actually has structure for.

## Suggested build order

Phase 2 (query rewriting, routing, context compression) unlocks the most value per unit of effort
and doesn't require new external dependencies. Phase 4's graph-as-parallel-path and multimodal
work are the biggest lifts and depend on Phase 2's router existing first (no point building three
retrieval paths without something to route between them). Phase 6 (permissions/tenancy/audit) only
matters once there's a real multi-user reason to need it — revisit when that's true, not before.
