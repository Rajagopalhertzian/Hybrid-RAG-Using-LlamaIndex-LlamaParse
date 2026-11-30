import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  deleteDocument,
  getHealthReady,
  getUploadStatus,
  listDocuments,
  queryStream,
  querySync,
  replaceDocument,
  uploadDocument,
} from "./api/client";
import { AuthPanel } from "./components/AuthPanel";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { Sidebar } from "./components/Sidebar";
import type {
  ChatMessage,
  ChatTurn,
  DocumentInfo,
  HealthReadyResponse,
  UserSession,
} from "./types";

const SESSION_STORAGE_KEY = "rag_doc_qa_session";

function loadSavedSession(): UserSession | null {
  try {
    const raw = sessionStorage.getItem(SESSION_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as UserSession) : null;
  } catch {
    return null;
  }
}

export function App() {
  const [session, setSession] = useState<UserSession | null>(loadSavedSession);
  const [health, setHealth] = useState<HealthReadyResponse>({ status: "degraded" });
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<{
    kind: "success" | "error" | "info";
    text: string;
  } | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sending, setSending] = useState(false);
  const [streamingEnabled, setStreamingEnabled] = useState(true);

  const handleLogout = useCallback(() => {
    sessionStorage.removeItem(SESSION_STORAGE_KEY);
    setSession(null);
    setDocuments([]);
    setMessages([]);
    setUploadNotice(null);
  }, []);

  const refreshHealth = useCallback(async () => {
    const res = await getHealthReady();
    setHealth(res);
  }, []);

  const refreshDocuments = useCallback(async () => {
    if (!session) return;
    setDocsLoading(true);
    try {
      const docs = await listDocuments(session.accessToken);
      setDocuments(docs);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        handleLogout();
      }
    } finally {
      setDocsLoading(false);
    }
  }, [session, handleLogout]);

  useEffect(() => {
    void refreshHealth();
    const timer = window.setInterval(() => void refreshHealth(), 30000);
    return () => window.clearInterval(timer);
  }, [refreshHealth]);

  useEffect(() => {
    if (session) {
      sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(session));
      void refreshDocuments();
    }
  }, [session, refreshDocuments]);

  async function handleUploadFile(file: File) {
    if (!session) return;
    setUploading(true);
    setUploadNotice({ kind: "info", text: `Uploading ${file.name}…` });

    try {
      const queued = await uploadDocument(session.accessToken, file);
      setUploadNotice({ kind: "info", text: `Parsing & indexing ${file.name}…` });

      const deadline = Date.now() + 180_000;
      while (Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 1200));
        const job = await getUploadStatus(session.accessToken, queued.job_id);
        if (job.status === "completed") {
          const chunks = job.metadata?.num_chunks ?? "?";
          setUploadNotice({
            kind: "success",
            text: `${file.name} indexed (${chunks} chunks)`,
          });
          await refreshDocuments();
          return;
        }
        if (job.status === "failed") {
          setUploadNotice({
            kind: "error",
            text: job.detail ?? `Failed to ingest ${file.name}`,
          });
          return;
        }
      }
      setUploadNotice({ kind: "error", text: "Timed out waiting for ingestion job." });
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        handleLogout();
        return;
      }
      setUploadNotice({
        kind: "error",
        text: err instanceof Error ? err.message : "Upload failed",
      });
    } finally {
      setUploading(false);
    }
  }

  async function handleReplaceDoc(docId: string, file: File) {
    if (!session) return;
    setUploading(true);
    setUploadNotice({ kind: "info", text: `Replacing with ${file.name}…` });
    try {
      const updated = await replaceDocument(session.accessToken, docId, file);
      setUploadNotice({
        kind: "success",
        text: `Updated ${updated.filename} (${updated.chunk_count} chunks)`,
      });
      await refreshDocuments();
    } catch (err) {
      setUploadNotice({
        kind: "error",
        text: err instanceof Error ? err.message : "Replace failed",
      });
    } finally {
      setUploading(false);
    }
  }

  async function handleDeleteDoc(docId: string, filename: string) {
    if (!session) return;
    try {
      await deleteDocument(session.accessToken, docId);
      setUploadNotice({ kind: "success", text: `Deleted ${filename}` });
      await refreshDocuments();
    } catch (err) {
      setUploadNotice({
        kind: "error",
        text: err instanceof Error ? err.message : "Delete failed",
      });
    }
  }

  async function handleSendQuestion(question: string) {
    if (!session || sending) return;

    const historyTurns: ChatTurn[] = messages
      .filter((m) => !m.streaming && m.content.trim().length > 0)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content.slice(0, 4000) }));

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: question,
      createdAt: new Date().toISOString(),
    };
    const assistantId = `a-${Date.now() + 1}`;
    const assistantPlaceholder: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      streaming: true,
      createdAt: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
    setSending(true);

    try {
      if (streamingEnabled) {
        await queryStream(session.accessToken, question, historyTurns, {
          onToken: (tok) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + tok } : m,
              ),
            );
          },
          onSources: (sources) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, sources } : m)),
            );
          },
          onDone: (meta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      streaming: false,
                      latencyMs: meta.latencyMs,
                      hallucinationRisk: meta.hallucinationRisk,
                    }
                  : m,
              ),
            );
          },
        });
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m)),
        );
      } else {
        const res = await querySync(session.accessToken, question, historyTurns);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: res.answer,
                  sources: res.sources,
                  latencyMs: res.latency_ms,
                  cached: res.cached,
                  hallucinationRisk: res.hallucination_risk,
                  streaming: false,
                }
              : m,
          ),
        );
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        handleLogout();
        return;
      }
      const errText = err instanceof Error ? err.message : "Query failed";
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? { ...m, content: `**Error:** ${errText}`, streaming: false }
            : m,
        ),
      );
    } finally {
      setSending(false);
    }
  }

  if (!session) {
    return <AuthPanel health={health} onAuthenticated={setSession} />;
  }

  return (
    <div className="app-layout">
      <Sidebar
        session={session}
        health={health}
        documents={documents}
        docsLoading={docsLoading}
        uploading={uploading}
        uploadNotice={uploadNotice}
        streamingEnabled={streamingEnabled}
        onToggleStreaming={setStreamingEnabled}
        onRefreshDocs={() => void refreshDocuments()}
        onUploadFile={(f) => void handleUploadFile(f)}
        onReplaceDoc={(id, f) => void handleReplaceDoc(id, f)}
        onDeleteDoc={(id, name) => void handleDeleteDoc(id, name)}
        onClearChat={() => setMessages([])}
        onLogout={handleLogout}
      />
      <ChatWorkspace
        messages={messages}
        sending={sending}
        hasDocuments={documents.length > 0}
        onSend={(q) => void handleSendQuestion(q)}
      />
    </div>
  );
}

export default App;
