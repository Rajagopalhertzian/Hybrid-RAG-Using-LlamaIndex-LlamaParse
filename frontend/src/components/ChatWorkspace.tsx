import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Bot,
  ChevronDown,
  ChevronUp,
  Clock,
  FileSearch,
  Send,
  Shield,
  Sparkles,
  User,
  Zap,
} from "lucide-react";
import type { ChatMessage, SourceItem } from "../types";

interface ChatWorkspaceProps {
  messages: ChatMessage[];
  sending: boolean;
  hasDocuments: boolean;
  onSend: (question: string) => void;
}

const STARTER_PROMPTS = [
  "What are our domestic and international travel meal reimbursement limits?",
  "What is the home-office equipment stipend and PTO carryover policy?",
  "What are the hotel lodging caps for high-cost metro cities?",
  "Summarize expense report submission deadlines and SLA.",
];

function SourcesDrawer({ sources }: { sources: SourceItem[] }) {
  const [open, setOpen] = useState(false);
  if (!sources.length) return null;

  return (
    <div className="sources-drawer">
      <button type="button" className="sources-toggle" onClick={() => setOpen((v) => !v)}>
        <FileSearch size={14} />
        <span>Sources ({sources.length})</span>
        {open ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
      </button>
      {open && (
        <div className="sources-list">
          {sources.map((src, idx) => (
            <div key={`${src.filename}-${src.page ?? 0}-${idx}`} className="source-item">
              <div className="source-head">
                <strong>
                  [{idx + 1}] {src.filename}
                </strong>
                <span>
                  {src.page ? `Page ${src.page}` : "Excerpt"} · Score {src.score.toFixed(2)}
                </span>
              </div>
              <p>{src.text}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ChatWorkspace({
  messages,
  sending,
  hasDocuments,
  onSend,
}: ChatWorkspaceProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  function submitQuery() {
    const trimmed = input.trim();
    if (!trimmed || sending) return;
    setInput("");
    onSend(trimmed);
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    submitQuery();
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitQuery();
    }
  }

  return (
    <main className="chat-main">
      <header className="chat-header">
        <div>
          <h1>Enterprise Document Assistant</h1>
          <p>
            Hybrid Search (Qdrant + BM25 + Cross-Encoder Rerank) · Grounded Citations via Groq
          </p>
        </div>
      </header>

      <div className="chat-scroll">
        {messages.length === 0 ? (
          <div className="chat-empty">
            <div className="empty-icon">
              <Sparkles size={28} />
            </div>
            <h2>Ask questions across your documents</h2>
            <p>
              {hasDocuments
                ? "Your knowledge base is ready. Pick a sample prompt or type your own question below."
                : "Upload a PDF, DOCX, TXT, or Markdown policy file in the sidebar to begin."}
            </p>
            <div className="starter-grid">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="starter-btn"
                  onClick={() => onSend(prompt)}
                  disabled={sending}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="messages-wrap">
            {messages.map((msg) => (
              <div key={msg.id} className={`msg-row ${msg.role}`}>
                <div className="msg-avatar">
                  {msg.role === "user" ? <User size={16} /> : <Bot size={16} />}
                </div>
                <div className="msg-bubble">
                  {msg.role === "assistant" ? (
                    <div className="markdown-body">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {msg.content || (msg.streaming ? "Thinking…" : "")}
                      </ReactMarkdown>
                      {msg.streaming && <span className="cursor">▍</span>}
                    </div>
                  ) : (
                    <p className="user-text">{msg.content}</p>
                  )}

                  {msg.role === "assistant" && !msg.streaming && (
                    <>
                      <div className="msg-metrics">
                        {msg.latencyMs !== undefined && (
                          <span>
                            <Clock size={12} /> {Math.round(msg.latencyMs)} ms
                          </span>
                        )}
                        {msg.cached && (
                          <span className="badge-cache">
                            <Zap size={12} /> Cached
                          </span>
                        )}
                        {msg.hallucinationRisk !== undefined && (
                          <span>
                            <Shield size={12} /> Grounding risk: {msg.hallucinationRisk.toFixed(2)}
                          </span>
                        )}
                      </div>
                      {msg.sources && <SourcesDrawer sources={msg.sources} />}
                    </>
                  )}
                </div>
              </div>
            ))}
            <div ref={endRef} />
          </div>
        )}
      </div>

      <form className="composer" onSubmit={handleSubmit}>
        <textarea
          rows={2}
          maxLength={1000}
          placeholder="Ask a question about your uploaded documents… (Enter to send, Shift+Enter for new line)"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={sending}
        />
        <div className="composer-actions">
          <span className="char-count">{input.length}/1000</span>
          <button
            type="submit"
            className="btn primary send-btn"
            disabled={sending || !input.trim()}
          >
            <Send size={15} />
            <span>{sending ? "Generating…" : "Send"}</span>
          </button>
        </div>
      </form>
    </main>
  );
}
