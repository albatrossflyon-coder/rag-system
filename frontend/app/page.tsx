"use client";

import { useState } from "react";
import ReactMarkdown from "react-markdown";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type Message = {
  role: "user" | "assistant";
  content: string;
  intent?: string;
  sources?: string[];
};

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function sendMessage() {
    const query = input.trim();
    if (!query || loading) return;

    setMessages((prev) => [...prev, { role: "user", content: query }]);
    setInput("");
    setLoading(true);
    setError(null);

    try {
      const res = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });

      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Request failed (${res.status})`);
      }

      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer, intent: data.intent, sources: data.sources },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter") sendMessage();
  }

  return (
    <div className="mx-auto flex h-full max-w-3xl flex-col px-4 py-6">
      <header className="mb-4 border-b border-black/10 pb-4">
        <h1 className="text-xl font-bold">AI Job-Hunter Copilot</h1>
        <p className="text-sm text-black/60">
          Ask about your live scored leads — general questions, ranking, or cover letter drafts.
        </p>
      </header>

      <div className="flex-1 space-y-4 overflow-y-auto">
        {messages.length === 0 && (
          <p className="text-sm text-black/40">
            Try: &ldquo;Which of my leads scored highest?&rdquo; or &ldquo;Draft a cover letter for
            the top remote AI automation role.&rdquo;
          </p>
        )}

        {messages.map((message, i) => (
          <div key={i} className={message.role === "user" ? "text-right" : "text-left"}>
            <div
              className={`inline-block max-w-[85%] rounded-lg px-4 py-2 text-sm ${
                message.role === "user" ? "bg-black text-white" : "bg-black/5 text-black"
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
            {message.role === "assistant" && message.sources && message.sources.length > 0 && (
              <div className="mt-1 text-xs text-black/40">
                {message.intent && <span className="mr-2 uppercase">[{message.intent}]</span>}
                Sources: {message.sources.join(", ")}
              </div>
            )}
          </div>
        ))}

        {loading && <div className="text-sm text-black/40">Thinking…</div>}
        {error && <div className="text-sm text-red-600">{error}</div>}
      </div>

      <div className="mt-4 flex gap-2 border-t border-black/10 pt-4">
        <input
          className="flex-1 rounded border border-black/20 px-3 py-2 text-sm"
          placeholder="Ask about your job leads…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={loading}
        />
        <button
          onClick={sendMessage}
          disabled={loading || !input.trim()}
          className="rounded bg-black px-4 py-2 text-sm font-bold text-white disabled:opacity-40"
        >
          Send
        </button>
      </div>
    </div>
  );
}
