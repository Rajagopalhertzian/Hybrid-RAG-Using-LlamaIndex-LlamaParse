export interface UserSession {
  accessToken: string;
  username: string;
  tenantId: string;
}

export interface DocumentInfo {
  id: string;
  filename: string;
  tenant_id: string;
  chunk_count: number;
  ingested_at: string;
  metadata: Record<string, unknown>;
}

export interface UploadJobStatus {
  job_id: string;
  status: "pending" | "processing" | "completed" | "failed" | string;
  detail?: string | null;
  updated_at?: string | null;
  metadata?: {
    num_chunks?: number;
    duration_ms?: number;
    doc_id?: string;
    [key: string]: unknown;
  } | null;
}

export interface SourceItem {
  filename: string;
  source: string;
  page?: number | null;
  score: number;
  text: string;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
  latencyMs?: number;
  cached?: boolean;
  hallucinationRisk?: number;
  streaming?: boolean;
  createdAt: string;
}

export interface HealthReadyResponse {
  status: "ready" | "degraded" | "unreachable";
  components?: {
    qdrant?: { status: string; host?: string; mode?: string };
    cache?: { status: string; backend?: string };
    query_engine?: { status: string; model?: string };
  };
}
