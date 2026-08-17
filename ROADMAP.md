# Roadmap — v3 ("Best RAG System Out There")

Source: Chris pasted a two-pass ChatGPT research report (2026-08-17, after the 9-item "Rolls-Royce
RAG" roadmap shipped) benchmarking commercial platforms (Azure AI Search, Bedrock Knowledge Bases,
Vertex AI RAG Engine, OpenAI Vector Stores, Pinecone, Elastic, Databricks, Weaviate, LlamaIndex,
Cohere) plus recent OSS/research (GraphRAG, LightRAG, GRADRAG) against what we'd already built.
Verdict: not missing an obvious category, but real gaps exist. Chris's direction: build all of it,
no time constraint — "I want to have the best rag system out there."

A third pass (same day, from Jim) added cutting-edge architectural techniques (ColPali, RAPTOR,
HippoRAG, Self-RAG/CRAG) plus deep feature lists for 6 industry verticals (Tech, Oil & Gas,
Healthcare, Pharma, Finance, Real Estate/AEC) — see [v3 addition](#v3-addition-industry-verticals--cutting-edge-architecture)
below. Unlike passes 1-2, almost none of this overlaps with what's built; it's genuinely net-new,
and most of it is industry-specific rather than general RAG capability, so it needs a
prioritization decision (which vertical, if any) rather than a straight build-it-all queue.

**This is next-session work.** The 9-item roadmap (BUILDLOG.md, 2026-08-17) is done, deployed, and
verified. This file is the mapping + build order for what comes after it.

## Recommended next session, in order

1. **v2 Phase 2: query rewriting, query routing, context compression.** Not just "next in line" —
   query routing is a literal prerequisite the v2 section already flagged for doing graph
   retrieval and multi-hop *right* later (a router to decide *when* graph retrieval helps, instead
   of assuming it always does). Building it first unblocks the bigger Phase 4 work, not just the
   lowest-effort option. No new external dependency.
2. **One Finance-vertical proof, not the full vertical.** Real 10-K/XBRL parsing needs actual
   finance documents to demonstrate on, which the corpus doesn't have — same gap solved for
   contradiction detection with the synthetic Contoso pair. Add one clearly-labeled synthetic
   finance document (mock 10-K excerpt, a real table) and build **table-matrix extraction**
   specifically: the most tractable of the four Finance items, and the one that's actually visible
   in an answer rather than invisible plumbing. Ties directly to the 2026-08-17 Finance Innovation
   Hub application without committing to the other five verticals or the rest of Finance's scope.

Everything else in this file (the rest of v2's Phase 2-6, and all of v3) stays mapped and ready,
picked up in whatever order makes sense once these two land.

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

---

## v3 addition: industry verticals + cutting-edge architecture

Checked honestly against the real codebase, same as passes 1-2 — near-zero overlap. This is
almost entirely net-new, and it's a different *kind* of work than everything above: passes 1-2
were general RAG capability (useful regardless of who uses the system); this pass is either
research-frontier technique (real effort, uncertain payoff for a corpus this size, same caution
already applied to GraphRAG/hierarchical in the original 9-item roadmap) or deeply
industry-specific (only valuable if that industry is actually a real target).

### Architectural & algorithmic additions

| Technique | What it does | Status | Note |
|---|---|---|---|
| ColPali / ColBERT (vision-native page retrieval) | Embeds document *pages* as images via a VLM, skipping OCR/parsing entirely | Not built | Corpus is plain text/JSON — no scanned/complex-layout documents exist to benefit from this yet |
| RAPTOR (hierarchical tree indexing) | Recursively clusters chunks, generates abstractive summaries at parent nodes | Not built | Different from our hierarchical retrieval (item 5) — ours ranks docs-then-chunks, RAPTOR builds a real summary tree for corpus-wide questions ("what are the overarching risks across 50 manuals") |
| HippoRAG (associative memory / personalized PageRank) | Multi-hop concept discovery over a knowledge graph, without LLM agent loops | Not built | Our `knowledge_graph.py` is a simple bipartite entity-document boost, not PageRank-style multi-hop traversal |
| Self-RAG / CRAG (reflection tokens, adaptive fallback) | Model emits `[Retrieve]`/`[IsRel]`/`[IsSup]` tokens, or falls back to external search on low relevance | Partial analog | The sufficiency-retry mechanism (widen + retry on `insufficient_evidence`) is conceptually similar to CRAG's low-relevance fallback, but not implemented via reflection tokens, and there's no external web-search fallback (deliberately scoped out of item 9) |
| Zero-trust governance proxy (in-flight PII/PHI redaction, RBAC, hash-chained audit) | Policy layer between retrieval and the LLM | Not built | Same gap already flagged as Phase 6 (permission-aware retrieval) in the v2 section above, now with a concrete mechanism (proxy layer) instead of just "permissions, somehow" |
| KV-cache / prompt-caching reuse | Reuses the model's cached context across repeated queries over stable documents | Not built | Real, cheap latency/cost win if the underlying provider supports prompt caching — worth checking before anything else in this section, since it's infrastructure, not a new capability |

### Industry verticals

None of these are built. Each vertical is its own real scope — listed here for reference, not
queued as work, until Chris picks which (if any) are worth building toward:

**1. Technology & Software Engineering** — AST-based code chunking (function/class/module
boundaries, not line counts), symbol/call-graph indexing across a repo, git diff/commit-lineage
filtering, sandboxed code execution to verify retrieved code blocks against real tests.

**2. Petrochemical, Oil & Gas, Heavy Industrial** — P&ID/CAD vectorization (computer vision on
piping diagrams into entity-relationship graphs), asset-tree/tag-ID indexing (`VALVE-104B` etc.),
engineering unit normalization (PSI vs. Bar), HAZOP/OSHA/API regulatory cross-referencing.

**3. Healthcare & Clinical Medicine** — clinical terminology grounding (SNOMED CT/ICD-10/RxNorm),
automated PHI/HIPAA de-identification, longitudinal patient-timeline ordering, guideline
verification against PubMed/UpToDate.

**4. Pharmaceuticals & Life Sciences** — SMILES/InChI molecular vectorization, clinical-trial
inclusion/exclusion criteria extraction, patent claims hierarchy (independent vs. dependent).

**5. Finance, FinTech & Banking** — XBRL/table-matrix extraction from 10-K/10-Q filings without
destroying row/column structure, point-in-time indexing (prevents lookahead bias in backtesting),
deterministic arithmetic validation (Assets = Liabilities + Equity, checked before context
injection), regulatory cryptographic lineage (chunk offsets + model hashes for SEC audits).

**6. Real Estate & AEC** — BIM/IFC 3D model metadata extraction into spatial indices, hierarchical
lease-clause navigation (document -> category -> micro-clause), geospatial/zoning filtering,
subcontract scope-matrix comparison across trades.

### Why Finance is worth naming specifically

Chris applied to a Forward Deployed Automation Developer role (Finance Innovation Hub, via US Tech
Solutions) on 2026-08-17 — same day this list arrived. The Finance vertical's items (XBRL
extraction, point-in-time indexing, deterministic arithmetic validation, audit lineage) map
directly onto that application's own language ("governance," "audit requirements," "enterprise
controls"), in a way the other five verticals don't connect to anything currently in motion. Not a
decision to build it — just the one vertical here with a concrete, present reason over the other
five, if a prioritization call has to be made.

### Suggested handling

Don't fold this into the Phase 1-6 queue above — it's structurally different work. If Chris wants
to build toward a vertical, that's its own scoping conversation (own spec, own effort estimate),
same discipline the knowledge-state agent (item 9) went through before building. The architectural
techniques (RAPTOR, HippoRAG, ColPali) are worth a from-scratch cost/benefit pass each, not a
blanket "yes" — same caution already applied to GraphRAG in the v2 section: real research, mixed
results depending on corpus and query type, not automatically better.
