import { useRef, useState, type ChangeEvent, type DragEvent } from "react";
import {
  BookOpenCheck,
  Building2,
  CheckCircle2,
  FileText,
  Loader2,
  LogOut,
  RefreshCw,
  Trash2,
  UploadCloud,
  XCircle,
} from "lucide-react";
import type { DocumentInfo, HealthReadyResponse, UserSession } from "../types";

interface SidebarProps {
  session: UserSession;
  health: HealthReadyResponse;
  documents: DocumentInfo[];
  docsLoading: boolean;
  uploading: boolean;
  uploadNotice: { kind: "success" | "error" | "info"; text: string } | null;
  streamingEnabled: boolean;
  onToggleStreaming: (enabled: boolean) => void;
  onRefreshDocs: () => void;
  onUploadFile: (file: File) => void;
  onReplaceDoc: (docId: string, file: File) => void;
  onDeleteDoc: (docId: string, filename: string) => void;
  onClearChat: () => void;
  onLogout: () => void;
}

export function Sidebar({
  session,
  health,
  documents,
  docsLoading,
  uploading,
  uploadNotice,
  streamingEnabled,
  onToggleStreaming,
  onRefreshDocs,
  onUploadFile,
  onReplaceDoc,
  onDeleteDoc,
  onClearChat,
  onLogout,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const replaceInputRef = useRef<HTMLInputElement | null>(null);
  const [replaceTargetId, setReplaceTargetId] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const isReady = health.status === "ready";
  const modelName = health.components?.query_engine?.model ?? "Groq";

  function handleFileSelected(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = "";
    }
  }

  function handleReplaceSelected(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file && replaceTargetId) {
      onReplaceDoc(replaceTargetId, file);
      setReplaceTargetId(null);
      e.target.value = "";
    }
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && !uploading) {
      onUploadFile(file);
    }
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div className="sidebar-brand">
          <div className="brand-badge sm">
            <BookOpenCheck size={18} />
          </div>
          <div>
            <h2>RAG Doc Q&amp;A</h2>
            <span className={`status-line ${isReady ? "ready" : "degraded"}`}>
              <span className="dot" />
              {isReady ? `Ready · ${modelName}` : `API ${health.status}`}
            </span>
          </div>
        </div>
      </div>

      <div className="user-card">
        <div>
          <div className="user-name">{session.username}</div>
          <div className="tenant-chip">
            <Building2 size={12} />
            <span>Tenant: {session.tenantId}</span>
          </div>
        </div>
        <button type="button" className="icon-btn" title="Sign out" onClick={onLogout}>
          <LogOut size={16} />
        </button>
      </div>

      <section className="sidebar-section">
        <div className="section-title">Upload Document</div>
        <div
          className={`dropzone ${dragging ? "dragging" : ""} ${uploading ? "disabled" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => !uploading && fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if ((e.key === "Enter" || e.key === " ") && !uploading) {
              fileInputRef.current?.click();
            }
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt,.md"
            hidden
            onChange={handleFileSelected}
          />
          {uploading ? (
            <>
              <Loader2 size={22} className="spin" />
              <span>Parsing &amp; indexing…</span>
            </>
          ) : (
            <>
              <UploadCloud size={22} />
              <span>Drop PDF, DOCX, TXT, MD or click</span>
              <small>Max 50 MB · Parsed with LlamaCloud v2</small>
            </>
          )}
        </div>

        {uploadNotice && (
          <div className={`notice ${uploadNotice.kind}`}>
            {uploadNotice.kind === "success" && <CheckCircle2 size={14} />}
            {uploadNotice.kind === "error" && <XCircle size={14} />}
            {uploadNotice.kind === "info" && <Loader2 size={14} className="spin" />}
            <span>{uploadNotice.text}</span>
          </div>
        )}
      </section>

      <section className="sidebar-section docs-section">
        <div className="section-header">
          <span className="section-title">Knowledge Base ({documents.length})</span>
          <button
            type="button"
            className="icon-btn"
            title="Refresh documents"
            onClick={onRefreshDocs}
            disabled={docsLoading}
          >
            <RefreshCw size={14} className={docsLoading ? "spin" : ""} />
          </button>
        </div>

        <input
          ref={replaceInputRef}
          type="file"
          accept=".pdf,.docx,.txt,.md"
          hidden
          onChange={handleReplaceSelected}
        />

        <div className="doc-list">
          {documents.length === 0 ? (
            <div className="empty-docs">No documents indexed for this tenant yet.</div>
          ) : (
            documents.map((doc) => (
              <div key={doc.id} className="doc-card">
                <div className="doc-main">
                  <FileText size={15} className="doc-icon" />
                  <div className="doc-meta">
                    <div className="doc-name" title={doc.filename}>
                      {doc.filename}
                    </div>
                    <div className="doc-sub">{doc.chunk_count} chunks</div>
                  </div>
                </div>
                <div className="doc-actions">
                  <button
                    type="button"
                    className="icon-btn"
                    title={`Replace ${doc.filename}`}
                    onClick={() => {
                      setReplaceTargetId(doc.id);
                      replaceInputRef.current?.click();
                    }}
                  >
                    <RefreshCw size={13} />
                  </button>
                  <button
                    type="button"
                    className="icon-btn danger"
                    title={`Delete ${doc.filename}`}
                    onClick={() => onDeleteDoc(doc.id, doc.filename)}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </section>

      <section className="sidebar-footer">
        <label className="toggle-row">
          <span>Stream responses (SSE)</span>
          <input
            type="checkbox"
            checked={streamingEnabled}
            onChange={(e) => onToggleStreaming(e.target.checked)}
          />
        </label>
        <button type="button" className="btn secondary full" onClick={onClearChat}>
          Clear Conversation
        </button>
      </section>
    </aside>
  );
}
