import { useState, type FormEvent } from "react";
import { BookOpenCheck, Building2, Lock, Mail, ShieldCheck, User } from "lucide-react";
import { loginUser, registerUser } from "../api/client";
import type { HealthReadyResponse, UserSession } from "../types";

interface AuthPanelProps {
  health: HealthReadyResponse;
  onAuthenticated: (session: UserSession) => void;
}

export function AuthPanel({ health, onAuthenticated }: AuthPanelProps) {
  const [tab, setTab] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [tenantId, setTenantId] = useState("default");
  const [email, setEmail] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const isReady = health.status === "ready";
  const modelName = health.components?.query_engine?.model ?? "Groq LLM";

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setNotice(null);

    if (!username.trim() || !password) {
      setError("Please enter both username and password.");
      return;
    }

    if (tab === "register") {
      if (username.trim().length < 3) {
        setError("Username must be at least 3 characters.");
        return;
      }
      if (password.length < 6) {
        setError("Password must be at least 6 characters.");
        return;
      }
      if (password !== confirmPassword) {
        setError("Passwords do not match.");
        return;
      }
    }

    setLoading(true);
    try {
      if (tab === "register") {
        await registerUser(username.trim(), password, tenantId.trim() || "default", email.trim());
        const tok = await loginUser(username.trim(), password);
        onAuthenticated({
          accessToken: tok.access_token,
          username: tok.username,
          tenantId: tok.tenant_id,
        });
      } else {
        const tok = await loginUser(username.trim(), password);
        onAuthenticated({
          accessToken: tok.access_token,
          username: tok.username,
          tenantId: tok.tenant_id,
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-shell">
      <div className="auth-card">
        <div className="auth-brand">
          <div className="brand-badge">
            <BookOpenCheck size={24} />
          </div>
          <div>
            <h1>RAG Document Q&amp;A</h1>
            <p>Multi-tenant Policy &amp; Knowledge Assistant</p>
          </div>
        </div>

        <div className={`health-pill ${isReady ? "ready" : "degraded"}`}>
          <span className="dot" />
          <span>
            {isReady
              ? `API Ready · ${modelName} · Qdrant + ${health.components?.cache?.backend ?? "cache"}`
              : `API Status: ${health.status}`}
          </span>
        </div>

        <div className="auth-tabs" role="tablist">
          <button
            type="button"
            className={tab === "login" ? "active" : ""}
            onClick={() => {
              setTab("login");
              setError(null);
            }}
          >
            Sign In
          </button>
          <button
            type="button"
            className={tab === "register" ? "active" : ""}
            onClick={() => {
              setTab("register");
              setError(null);
            }}
          >
            Create Account
          </button>
        </div>

        {error && <div className="alert error">{error}</div>}
        {notice && <div className="alert success">{notice}</div>}

        <form onSubmit={handleSubmit} className="auth-form">
          <label>
            <span>Username</span>
            <div className="input-wrap">
              <User size={16} />
              <input
                type="text"
                placeholder="e.g. rajagopal"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                autoComplete="username"
                required
              />
            </div>
          </label>

          {tab === "register" && (
            <>
              <label>
                <span>Tenant / Organization ID</span>
                <div className="input-wrap">
                  <Building2 size={16} />
                  <input
                    type="text"
                    placeholder="e.g. acme-corp"
                    value={tenantId}
                    onChange={(e) => setTenantId(e.target.value)}
                    required
                  />
                </div>
              </label>

              <label>
                <span>Email (optional)</span>
                <div className="input-wrap">
                  <Mail size={16} />
                  <input
                    type="email"
                    placeholder="you@company.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    autoComplete="email"
                  />
                </div>
              </label>
            </>
          )}

          <label>
            <span>Password</span>
            <div className="input-wrap">
              <Lock size={16} />
              <input
                type="password"
                placeholder="••••••••"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete={tab === "login" ? "current-password" : "new-password"}
                required
              />
            </div>
          </label>

          {tab === "register" && (
            <label>
              <span>Confirm Password</span>
              <div className="input-wrap">
                <Lock size={16} />
                <input
                  type="password"
                  placeholder="••••••••"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  autoComplete="new-password"
                  required
                />
              </div>
            </label>
          )}

          <button type="submit" className="btn primary full" disabled={loading}>
            {loading
              ? tab === "login"
                ? "Signing in…"
                : "Creating account…"
              : tab === "login"
                ? "Sign In"
                : "Create Account & Sign In"}
          </button>
        </form>

        <div className="auth-footer">
          <ShieldCheck size={14} />
          <span>Tenant-isolated Qdrant collections · LlamaCloud v2 · Groq</span>
        </div>
      </div>
    </div>
  );
}
