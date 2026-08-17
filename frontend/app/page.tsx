"use client";

import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const DEMO_ONLY = process.env.NEXT_PUBLIC_DEMO_ONLY === "true";

type Mode = "personal" | "demo";
type Confidence = "high_confidence" | "medium_confidence" | "insufficient_evidence";

type Citation = {
  claim: string;
  source: string;
  exists: boolean;
  supported: boolean;
  similarity: number | null;
};

type CitationCheck = {
  checked: number;
  supported: number;
  citations: Citation[];
};

type Message = {
  role: "user" | "assistant";
  content: string;
  intent?: string;
  sources?: string[];
  confidence?: Confidence;
  citationCheck?: CitationCheck;
  retrievalRetried?: boolean;
};

const MODE_COPY: Record<Mode, { label: string; blurb: string; placeholder: string; empty: string }> = {
  personal: {
    label: "Personal",
    blurb: "The full agent over Chris's real, live-scraped job leads — answers questions, ranks leads, drafts cover letters.",
    placeholder: "Ask about the leads, or say “rank my top 3”…",
    empty: "Try: “Which of my leads scored highest?” or “Draft a cover letter for the top remote AI automation role.”",
  },
  demo: {
    label: "Public Demo",
    blurb: "Same retrieval pipeline, indexed only from real public job postings — nothing private, safe to try.",
    placeholder: "Ask about the public postings…",
    empty: "Try: “What remote software jobs are available?” — every answer here is checked and scored live.",
  },
};

const CONFIDENCE_COPY: Record<Confidence, { label: string; fg: string; bg: string }> = {
  high_confidence: { label: "High confidence", fg: "var(--confidence-high)", bg: "var(--confidence-high-bg)" },
  medium_confidence: { label: "Medium confidence", fg: "var(--confidence-medium)", bg: "var(--confidence-medium-bg)" },
  insufficient_evidence: { label: "Insufficient evidence", fg: "var(--confidence-low)", bg: "var(--confidence-low-bg)" },
};

function ConfidenceBadge({ confidence }: { confidence: Confidence }) {
  const copy = CONFIDENCE_COPY[confidence];
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium"
      style={{ color: copy.fg, background: copy.bg }}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ background: copy.fg }} aria-hidden />
      {copy.label}
    </span>
  );
}

function RetryNote() {
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-[var(--ink-muted)]">
      <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden>
        <path
          d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9M13.5 2v3.2h-3.2"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
      Widened its search once before answering
    </span>
  );
}

function CitationDisclosure({ check }: { check: CitationCheck }) {
  if (check.checked === 0) return null;
  return (
    <details className="group mt-2 text-xs">
      <summary className="flex cursor-pointer list-none items-center gap-1.5 text-[var(--ink-muted)] hover:text-[var(--ink)]">
        <svg
          width="10"
          height="10"
          viewBox="0 0 10 10"
          fill="none"
          className="transition-transform duration-200 group-open:rotate-90"
          aria-hidden
        >
          <path d="M3 1.5L7 5L3 8.5" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        {check.supported}/{check.checked} citation{check.checked === 1 ? "" : "s"} verified
      </summary>
      <ul className="mt-2 space-y-2 border-l border-[var(--line)] pl-3">
        {check.citations.map((citation, i) => (
          <li key={i} className="space-y-0.5">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
              <span
                className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-[9px] font-bold"
                style={
                  citation.supported
                    ? { color: "var(--confidence-high)", background: "var(--confidence-high-bg)" }
                    : { color: "var(--confidence-low)", background: "var(--confidence-low-bg)" }
                }
                aria-hidden
              >
                {citation.supported ? "✓" : "!"}
              </span>
              <span className="font-mono-tabular text-[var(--ink-muted)]">{citation.source}</span>
              {citation.similarity !== null && (
                <span className="font-mono-tabular text-[var(--ink-faint)]">
                  sim {citation.similarity.toFixed(3)}
                </span>
              )}
              {!citation.exists && (
                <span className="text-[var(--confidence-low)]">source not in retrieved context</span>
              )}
            </div>
            <p className="text-[var(--ink-faint)]">&ldquo;{citation.claim.slice(0, 140)}{citation.claim.length > 140 ? "…" : ""}&rdquo;</p>
          </li>
        ))}
      </ul>
    </details>
  );
}

function ModeToggle({ mode, onChange, disabled }: { mode: Mode; onChange: (m: Mode) => void; disabled: boolean }) {
  return (
    <div className="inline-flex rounded-full border border-[var(--line)] bg-[var(--paper-raised)] p-0.5" role="tablist" aria-label="Corpus mode">
      {(Object.keys(MODE_COPY) as Mode[]).map((m) => (
        <button
          key={m}
          role="tab"
          aria-selected={mode === m}
          disabled={disabled}
          onClick={() => onChange(m)}
          className={`rounded-full px-3.5 py-1.5 text-sm font-medium transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-50 ${
            mode === m ? "bg-[var(--hero-accent)] text-[var(--accent-contrast)]" : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
          }`}
        >
          {MODE_COPY[m].label}
        </button>
      ))}
    </div>
  );
}

const TERMINAL_SCRIPT: { text: string; prompt?: boolean; accent?: boolean; success?: boolean; stage?: string }[] = [
  { text: 'rag-system ask "What does career-ops do?"', prompt: true },
  { text: "▸ hybrid retrieval ..... BM25 + vector search, 165 chunks", stage: "retrieval" },
  { text: "▸ rerank ............... embedding similarity, top 5", stage: "retrieval" },
  { text: "▸ generate ............. grounded, cited", stage: "generate" },
  { text: "▸ citation check ....... 3/3 verified", stage: "citation" },
  { text: "▸ confidence ........... high", accent: true, stage: "confidence" },
  { text: "✓ answered in 2.1s", success: true },
];

function terminalLineColor(line: { prompt?: boolean; accent?: boolean; success?: boolean }): string {
  if (line.prompt) return "text-[var(--hero-text)]";
  if (line.success) return "text-[#3ddc84]";
  if (line.accent) return "text-[var(--hero-accent)]";
  return "text-[var(--hero-text-muted)]";
}

function AnimatedTerminal({ onStageChange }: { onStageChange?: (stage: string | undefined) => void } = {}) {
  const [lineIndex, setLineIndex] = useState(0);
  const [charIndex, setCharIndex] = useState(0);

  useEffect(() => {
    if (lineIndex >= TERMINAL_SCRIPT.length) {
      const resetTimer = setTimeout(() => {
        setLineIndex(0);
        setCharIndex(0);
      }, 2600);
      return () => clearTimeout(resetTimer);
    }

    const currentLine = TERMINAL_SCRIPT[lineIndex].text;
    if (charIndex < currentLine.length) {
      const typingTimer = setTimeout(() => setCharIndex((c) => c + 1), 16 + Math.random() * 22);
      return () => clearTimeout(typingTimer);
    }

    const lineTimer = setTimeout(() => {
      setLineIndex((l) => l + 1);
      setCharIndex(0);
    }, 380);
    return () => clearTimeout(lineTimer);
  }, [lineIndex, charIndex]);

  useEffect(() => {
    onStageChange?.(TERMINAL_SCRIPT[lineIndex]?.stage);
  }, [lineIndex, onStageChange]);

  const completedLines = TERMINAL_SCRIPT.slice(0, lineIndex);
  const isTyping = lineIndex < TERMINAL_SCRIPT.length;
  const currentLine = isTyping ? TERMINAL_SCRIPT[lineIndex] : null;

  return (
    <>
      {completedLines.map((line, i) => (
        <div key={i} className={terminalLineColor(line)}>
          {line.prompt && <span className="text-[var(--hero-accent)]">$ </span>}
          {line.text}
        </div>
      ))}
      {currentLine && (
        <div className={terminalLineColor(currentLine)}>
          {currentLine.prompt && <span className="text-[var(--hero-accent)]">$ </span>}
          {currentLine.text.slice(0, charIndex)}
          <span className="animate-caret text-[var(--hero-accent)]">▍</span>
        </div>
      )}
    </>
  );
}

const FILE_TREE: { label: string; depth: number; stage?: string }[] = [
  { label: "rag-system/", depth: 0 },
  { label: "api/", depth: 1 },
  { label: "main.py", depth: 2 },
  { label: "src/", depth: 1 },
  { label: "retrieval/", depth: 2, stage: "retrieval" },
  { label: "hybrid_retriever.py", depth: 3, stage: "retrieval" },
  { label: "vector_store.py", depth: 3, stage: "retrieval" },
  { label: "verification/", depth: 2, stage: "citation" },
  { label: "citation_checker.py", depth: 3, stage: "citation" },
  { label: "confidence.py", depth: 3, stage: "confidence" },
  { label: "agent/graph.py", depth: 2, stage: "generate" },
  { label: "eval_benchmark.py", depth: 1 },
  { label: "mcp_server.py", depth: 1 },
];

function FileTreePane({ activeStage }: { activeStage?: string }) {
  return (
    <div className="hidden w-52 shrink-0 border-r border-[var(--hero-line)] px-3 py-4 font-mono-tabular text-xs text-[var(--hero-text-muted)] lg:block">
      <div className="mb-3 tracking-wide text-[var(--hero-text-muted)]">EXPLORER</div>
      <ul className="space-y-1.5">
        {FILE_TREE.map((item, i) => {
          const active = !!item.stage && item.stage === activeStage;
          return (
            <li
              key={i}
              style={{ paddingLeft: `${item.depth * 11}px` }}
              className={
                active
                  ? "-mx-1 rounded bg-[var(--hero-accent)]/10 px-1 text-[var(--hero-accent)] transition-colors duration-300"
                  : item.depth <= 1
                    ? "text-[var(--hero-text)]"
                    : ""
              }
            >
              {item.label}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

const ARCHITECTURE_POINTS: { text: string; stage?: string }[] = [
  { text: "Hybrid BM25 + real semantic vector search (fastembed + Chroma)", stage: "retrieval" },
  { text: "Persistent vector database — a restart doesn't re-embed", stage: "retrieval" },
  { text: "Every citation checked against its source, not just trusted", stage: "citation" },
  { text: "3-state confidence: high / medium / insufficient evidence", stage: "confidence" },
  { text: "Auto-retry once when evidence comes back insufficient", stage: "confidence" },
  { text: "Public demo corpus, fully isolated from the private one" },
];

function DescriptionPane({ activeStage }: { activeStage?: string }) {
  return (
    <div className="hidden w-64 shrink-0 border-l border-[var(--hero-line)] px-4 py-4 lg:block">
      <div className="mb-3 font-mono-tabular text-xs tracking-wide text-[var(--hero-text-muted)]">WHAT THIS IS</div>
      <ul className="space-y-2.5 text-[13px] leading-snug text-[var(--hero-text-muted)]">
        {ARCHITECTURE_POINTS.map((point, i) => {
          const active = !!point.stage && point.stage === activeStage;
          return (
            <li
              key={i}
              className={`-mx-1 flex gap-2 rounded px-1 transition-colors duration-300 ${active ? "bg-[var(--hero-accent)]/10 text-[var(--hero-text)]" : ""}`}
            >
              <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-[var(--hero-accent)]" aria-hidden />
              {point.text}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function IdeMockup() {
  const [activeStage, setActiveStage] = useState<string | undefined>(undefined);

  return (
    <div className="mx-auto w-full max-w-4xl overflow-hidden rounded-xl border border-[var(--hero-line)] bg-[var(--hero-bg-raised)] shadow-2xl shadow-black/40">
      <div className="flex items-center gap-1.5 border-b border-[var(--hero-line)] px-4 py-3">
        <span className="h-2.5 w-2.5 rounded-full bg-[#ff5f56]" aria-hidden />
        <span className="h-2.5 w-2.5 rounded-full bg-[#ffbd2e]" aria-hidden />
        <span className="h-2.5 w-2.5 rounded-full bg-[#27c93f]" aria-hidden />
        <span className="ml-2 font-mono-tabular text-xs text-[var(--hero-text-muted)]">rag-system — live pipeline</span>
      </div>
      <div className="flex">
        <FileTreePane activeStage={activeStage} />
        <div className="min-h-[280px] flex-1 space-y-1.5 px-4 py-4 font-mono-tabular text-[13px] leading-relaxed">
          <AnimatedTerminal onStageChange={setActiveStage} />
        </div>
        <DescriptionPane activeStage={activeStage} />
      </div>
    </div>
  );
}

function Hero() {
  return (
    <section className="relative overflow-hidden bg-[var(--hero-bg)] px-4 py-20 text-[var(--hero-text)] sm:py-28">
      <div className="hero-grid pointer-events-none absolute inset-0" aria-hidden />
      <div className="relative mx-auto flex max-w-5xl flex-col items-center gap-14">
        <div className="text-center">
          <h1
            className="text-5xl leading-[1.05] font-bold tracking-tight sm:text-6xl"
            style={{ fontFamily: "var(--font-display-stack)" }}
          >
            A RAG system
            <br />
            that shows its work.
          </h1>
          <p className="mx-auto mt-6 max-w-xl text-lg text-[var(--hero-text-muted)]">
            Hybrid BM25 + real semantic search, a persistent vector database, and every claim checked against its
            source before you see it — not an LLM with a search tool bolted on.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <a
              href="#app"
              className="rounded-full bg-[var(--hero-accent)] px-6 py-3 text-sm font-semibold text-[#0b0c0f] transition-transform duration-150 hover:scale-[1.03]"
            >
              Try It Live ↓
            </a>
            <a
              href="https://github.com/albatrossflyon-coder/rag-system"
              target="_blank"
              rel="noreferrer"
              className="rounded-full border border-[var(--hero-line)] px-6 py-3 text-sm font-semibold text-[var(--hero-text)] transition-colors duration-150 hover:border-[var(--hero-text-muted)]"
            >
              View on GitHub
            </a>
          </div>

          <div className="mx-auto mt-10 flex max-w-md flex-wrap justify-center gap-x-6 gap-y-2 font-mono-tabular text-sm text-[var(--hero-text-muted)] lg:mx-0 lg:justify-start">
            <span>
              <span className="text-[var(--hero-accent)]">100%</span> retrieval hit rate
            </span>
            <span>
              <span className="text-[var(--hero-accent)]">80%</span> citations verified
            </span>
            <span>
              <span className="text-[var(--hero-accent)]">2</span> isolated corpora
            </span>
          </div>
        </div>

        <div className="flex flex-1 justify-center">
          <IdeMockup />
        </div>
      </div>
    </section>
  );
}

export default function Home() {
  const [mode, setMode] = useState<Mode>(DEMO_ONLY ? "demo" : "personal");
  const [messagesByMode, setMessagesByMode] = useState<Record<Mode, Message[]>>({ personal: [], demo: [] });
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const messages = messagesByMode[mode];

  function appendMessage(m: Mode, message: Message) {
    setMessagesByMode((prev) => ({ ...prev, [m]: [...prev[m], message] }));
  }

  async function sendMessage() {
    const query = input.trim();
    if (!query || loading) return;

    const activeMode = mode;
    appendMessage(activeMode, { role: "user", content: query });
    setInput("");
    setLoading(true);
    setError(null);

    try {
      const endpoint = activeMode === "personal" ? "/chat" : "/demo/ask";
      const res = await fetch(`${API_URL}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });

      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Request failed (${res.status})`);
      }

      const data = await res.json();
      appendMessage(activeMode, {
        role: "assistant",
        content: data.answer,
        intent: data.intent,
        sources: data.sources,
        confidence: data.confidence,
        citationCheck: data.citation_check,
        retrievalRetried: data.retrieval_retried,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter") sendMessage();
  }

  const copy = MODE_COPY[mode];

  return (
    <>
      <Hero />
      <div id="app" className="mx-auto flex min-h-screen max-w-3xl flex-col px-4 py-6 scroll-mt-6">
      <header className="mb-4 space-y-3 border-b border-[var(--line)] pb-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2
              className="text-xl font-semibold tracking-tight text-[var(--ink)]"
              style={{ fontFamily: "var(--font-display-stack)" }}
            >
              AI Job-Hunter Copilot
            </h2>
            <p className="mt-1 text-sm text-[var(--ink-muted)]">{copy.blurb}</p>
          </div>
          {DEMO_ONLY ? (
            <span className="inline-flex items-center rounded-full border border-[var(--line)] bg-[var(--paper-raised)] px-3.5 py-1.5 text-sm font-medium text-[var(--ink-muted)]">
              Public Demo
            </span>
          ) : (
            <ModeToggle mode={mode} onChange={setMode} disabled={loading} />
          )}
        </div>
      </header>

      <div className="flex-1 space-y-4 overflow-y-auto">
        {messages.length === 0 && <p className="text-sm text-[var(--ink-faint)]">{copy.empty}</p>}

        {messages.map((message, i) => (
          <div key={i} className={`animate-rise-in ${message.role === "user" ? "text-right" : "text-left"}`}>
            <div
              className={`inline-block max-w-[85%] rounded-2xl px-4 py-2.5 text-sm ${
                message.role === "user"
                  ? "bg-[var(--ink)] text-[var(--accent-contrast)]"
                  : "border border-[var(--line)] bg-[var(--paper-raised)] text-[var(--ink)]"
              }`}
            >
              {message.role === "assistant" ? (
                <div className="prose prose-sm max-w-none prose-p:my-2 prose-table:text-xs">
                  <ReactMarkdown>{message.content}</ReactMarkdown>
                </div>
              ) : (
                <span className="whitespace-pre-wrap">{message.content}</span>
              )}
            </div>

            {message.role === "assistant" && (
              <div className="mt-1.5 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  {message.confidence && <ConfidenceBadge confidence={message.confidence} />}
                  {message.intent && (
                    <span className="rounded-full border border-[var(--line)] px-2.5 py-1 text-xs font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                      {message.intent}
                    </span>
                  )}
                  {message.retrievalRetried && <RetryNote />}
                </div>
                {message.sources && message.sources.length > 0 && (
                  <p className="text-xs text-[var(--ink-faint)]">Sources: {message.sources.join(", ")}</p>
                )}
                {message.citationCheck && <CitationDisclosure check={message.citationCheck} />}
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="flex items-center gap-1.5 text-sm text-[var(--ink-faint)]">
            <span className="h-1.5 w-1.5 animate-pulse-fade rounded-full bg-current [animation-delay:0ms]" />
            <span className="h-1.5 w-1.5 animate-pulse-fade rounded-full bg-current [animation-delay:160ms]" />
            <span className="h-1.5 w-1.5 animate-pulse-fade rounded-full bg-current [animation-delay:320ms]" />
          </div>
        )}
        {error && <div className="text-sm" style={{ color: "var(--confidence-low)" }}>{error}</div>}
      </div>

      <div className="mt-4 flex gap-2 border-t border-[var(--line)] pt-4">
        <input
          className="flex-1 rounded-full border border-[var(--line)] bg-[var(--paper-raised)] px-4 py-2.5 text-sm"
          placeholder={copy.placeholder}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={loading}
        />
        <button
          onClick={sendMessage}
          disabled={loading || !input.trim()}
          className="rounded-full bg-[var(--hero-accent)] px-5 py-2.5 text-sm font-semibold text-[var(--accent-contrast)] transition-opacity hover:scale-[1.03] disabled:opacity-40 disabled:hover:scale-100"
        >
          Send
        </button>
      </div>
      </div>
    </>
  );
}
