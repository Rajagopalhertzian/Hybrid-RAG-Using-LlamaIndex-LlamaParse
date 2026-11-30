import type {
  ChatTurn,
  DocumentInfo,
  HealthReadyResponse,
  SourceItem,
  UploadJobStatus,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function parseError(resp: Response): Promise<string> {
  try {
    const data = await resp.json();
    if (typeof data?.detail === "string") return data.detail;
    if (Array.isArray(data?.detail)) {
      return data.detail.map((d: { msg?: string }) => d.msg ?? "Validation error").join(", ");
    }
    return resp.statusText || "Request failed";
  } catch {
    return resp.statusText || `HTTP ${resp.status}`;
  }
}

function authHeaders(token: string, extra?: Record<string, string>): Record<string, string> {
  return {
    Authorization: `Bearer ${token}`,
    ...extra,
  };
}

export async function getHealthReady(): Promise<HealthReadyResponse> {
  try {
    const resp = await fetch(`${API_BASE}/health/ready`);
    const data = (await resp.json()) as HealthReadyResponse;
    return data;
  } catch {
    return { status: "unreachable" };
  }
}

export async function registerUser(
  username: string,
  password: string,
  tenantId: string,
  email?: string,
): Promise<{ user_id: string; username: string; tenant_id: string }> {
  const resp = await fetch(`${API_BASE}/api/v1/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      username,
      password,
      tenant_id: tenantId || "default",
      email: email || undefined,
    }),
  });
  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
  return resp.json();
}

export async function loginUser(
  username: string,
  password: string,
): Promise<{ access_token: string; tenant_id: string; username: string }> {
  const body = new URLSearchParams();
  body.set("username", username);
  body.set("password", password);

  const resp = await fetch(`${API_BASE}/api/v1/auth/token`, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: body.toString(),
  });
  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
  return resp.json();
}

export async function listDocuments(token: string): Promise<DocumentInfo[]> {
  const resp = await fetch(`${API_BASE}/api/v1/documents`, {
    headers: authHeaders(token),
  });
  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
  const data = await resp.json();
  return data.documents ?? [];
}

export async function uploadDocument(
  token: string,
  file: File,
): Promise<{ job_id: string; filename: string; tenant_id: string }> {
  const form = new FormData();
  form.append("file", file);

  const resp = await fetch(`${API_BASE}/api/v1/upload`, {
    method: "POST",
    headers: authHeaders(token),
    body: form,
  });
  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
  return resp.json();
}

export async function getUploadStatus(token: string, jobId: string): Promise<UploadJobStatus> {
  const resp = await fetch(`${API_BASE}/api/v1/upload/status/${encodeURIComponent(jobId)}`, {
    headers: authHeaders(token),
  });
  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
  return resp.json();
}

export async function replaceDocument(
  token: string,
  docId: string,
  file: File,
): Promise<DocumentInfo> {
  const form = new FormData();
  form.append("file", file);

  const resp = await fetch(`${API_BASE}/api/v1/documents/${encodeURIComponent(docId)}`, {
    method: "PUT",
    headers: authHeaders(token),
    body: form,
  });
  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
  return resp.json();
}

export async function deleteDocument(token: string, docId: string): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/v1/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
}

export async function querySync(
  token: string,
  query: string,
  chatHistory: ChatTurn[],
): Promise<{
  answer: string;
  sources: SourceItem[];
  latency_ms: number;
  cached: boolean;
  hallucination_risk: number;
}> {
  const resp = await fetch(`${API_BASE}/api/v1/query`, {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      query,
      chat_history: chatHistory.length > 0 ? chatHistory : undefined,
      use_cache: true,
    }),
  });
  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
  return resp.json();
}

export async function queryStream(
  token: string,
  query: string,
  chatHistory: ChatTurn[],
  callbacks: {
    onToken: (tokenText: string) => void;
    onSources: (sources: SourceItem[]) => void;
    onDone: (meta: { latencyMs?: number; hallucinationRisk?: number }) => void;
  },
): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/v1/query/stream`, {
    method: "POST",
    headers: authHeaders(token, {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    }),
    body: JSON.stringify({
      query,
      chat_history: chatHistory.length > 0 ? chatHistory : undefined,
    }),
  });

  if (!resp.ok) throw new ApiError(await parseError(resp), resp.status);
  if (!resp.body) throw new ApiError("Empty response stream", 500);

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith("data: ")) continue;
      const payload = JSON.parse(line.slice(6)) as {
        type: string;
        content?: string;
        sources?: SourceItem[];
        latency_ms?: number;
        hallucination_risk?: number;
      };
      if (payload.type === "token" && payload.content) {
        callbacks.onToken(payload.content);
      } else if (payload.type === "sources" && payload.sources) {
        callbacks.onSources(payload.sources);
      } else if (payload.type === "done") {
        callbacks.onDone({
          latencyMs: payload.latency_ms,
          hallucinationRisk: payload.hallucination_risk,
        });
      }
    }
  }
}
