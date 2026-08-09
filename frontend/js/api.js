/**
 * api.js — thin fetch wrapper connecting the frontend to the FastAPI backend.
 *
 * Set window.API_BASE_URL before this script loads (or edit the default
 * below) to point at your deployed backend, e.g.:
 *   <script>window.API_BASE_URL = "https://your-backend.onrender.com";</script>
 */

const API_BASE_URL = window.API_BASE_URL || "http://127.0.0.1:8000";

async function _post(path, body) {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const errJson = await res.json();
      detail = errJson.detail ? JSON.stringify(errJson.detail) : detail;
    } catch (_) {
      /* ignore parse errors */
    }
    throw new Error(`API error ${res.status}: ${detail}`);
  }
  return res.json();
}

const Api = {
  /**
   * Engine A — generate a structured AI audit for a business.
   * @param {object} payload matches backend AuditRequest schema
   */
  generateAudit(payload) {
    return _post("/api/v1/audit/generate", payload);
  },

  /**
   * Engine B — send one turn to the industry-specific demo agent.
   * @param {{session_id: string, industry: string, message: string}} payload
   */
  demoChat(payload) {
    return _post("/api/v1/demo/chat", payload);
  },

  /**
   * Dedicated AI Audit Conversion Assistant — explains the audit, helps with
   * questions while filling it out, and nudges toward completion/connect.
   * @param {{session_id: string, industry: string, message: string}} payload
   */
  auditAssistantChat(payload) {
    return _post("/api/v1/audit-assistant/chat", payload);
  },

  /**
   * Capture a lead from the CTA / booking form.
   * @param {object} payload matches backend LeadRequest schema
   */
  submitLead(payload) {
    return _post("/api/v1/leads", payload);
  },

  health() {
    return fetch(`${API_BASE_URL}/api/v1/health`).then((r) => r.json());
  },
};

/** Small helper: stable per-browser session id for demo chat continuity. */
function getOrCreateSessionId() {
  const key = "ai_demo_session_id";
  let id = localStorage.getItem(key);
  if (!id) {
    id = "sess_" + Math.random().toString(36).slice(2) + Date.now().toString(36);
    localStorage.setItem(key, id);
  }
  return id;
}