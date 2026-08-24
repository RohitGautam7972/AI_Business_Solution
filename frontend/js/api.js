/**
 * api.js — thin fetch wrapper connecting the frontend to the FastAPI backend.
 *
 * Automatically resolves API_BASE_URL and provides graceful fallback when offline.
 */

function getApiBaseUrl() {
  if (window.API_BASE_URL) return window.API_BASE_URL;
  const meta = document.querySelector('meta[name="api-base-url"]');
  if (meta && meta.content) return meta.content;
  const host = window.location.hostname;
  if (host === "localhost" || host === "127.0.0.1" || host === "") {
    return "http://127.0.0.1:8000";
  }
  return window.location.origin;
}

const API_BASE_URL = getApiBaseUrl();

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

function getLocalAssistantReply(payload) {
  const text = (payload.message || "").trim().toLowerCase();
  const auditResult = payload?.audit_context?.audit_result;
  let reply = "";
  let suggestions = [
    "✨ Start AI Audit",
    "What problems does the audit solve?",
    "How does the audit work?",
  ];

  // -----------------------------------------------------------------------
  // 1. POST-AUDIT FALLBACK (If an audit is complete, format the real report)
  // -----------------------------------------------------------------------
  if (auditResult || ["summarize", "summary", "report", "my audit", "opportunities"].some((kw) => text.includes(kw))) {
    if (auditResult) {
      const bizName = auditResult.business_name || payload?.audit_context?.answers?.business_name || "Your Business";
      const summary = auditResult.executive_summary || auditResult.summary || "";
      const solutions = auditResult.solutions || auditResult.opportunities || [];
      
      let reportText = `### Audit Complete: ${bizName}\n\n${summary}\n\n`;
      if (solutions.length > 0) {
        reportText += `#### Opportunities Found:\n\n`;
        solutions.forEach((sol) => {
          const title = sol.title || sol.solution_name || "";
          const cat = sol.category || sol.type || "Opportunity";
          const prob = sol.problem_addressed || sol.problem || "";
          const works = Array.isArray(sol.how_it_works) ? sol.how_it_works.join(" ") : (sol.how_it_works || sol.solution || "");
          const hrs = sol.estimated_hours_saved_weekly || sol.time_saved || "";
          const cost = sol.estimated_cost_saved_weekly_inr || sol.money_saved || "";
          
          let impact = "";
          if (hrs) impact += `~${hrs} hrs/week saved`;
          if (cost) impact += ` | ~₹${typeof cost === "number" ? cost.toLocaleString("en-IN") : cost}/week saved`;
          
          reportText += `**${title}** (\`${cat}\`)\n* **Problem:** ${prob}\n* **How it works:** ${works}\n* **Impact:** ${impact.trim(' |')}\n\n`;
        });
      }

      return Promise.resolve({
        session_id: payload.session_id,
        reply: reportText.trim(),
        suggested_replies: [
          "How do we implement the quick wins?",
          "Tell me more about high impact solutions",
        ],
      });
    }
  }

  // -----------------------------------------------------------------------
  // 2. PRE-AUDIT / GENERAL FORM HELP FALLBACKS
  // -----------------------------------------------------------------------
  if (!text || ["hi", "hello", "hey", "hii", "hi!", "hii"].some((g) => text === g)) {
    reply = "Hi there! 👋 I'm your AI Business Assistant. I can help you discover where AI can save your team time, reduce errors, and simplify repeat work. Ask me anything about the audit!";
  } else if (text.includes("problem") || text.includes("solve") || text.includes("why")) {
    reply = "The AI Audit helps solve 3 main operational challenges:\n\n• ⏱️ **Time Waste**: Identifies manual repeat tasks taking up team hours.\n• ❌ **Human Error**: Pinpoints error-prone workflows that can be standardized.\n• 🎯 **Unclear Strategy**: Gives you a clear, prioritized AI roadmap tailored to your business.";
  } else if (text.includes("how") && (text.includes("work") || text.includes("audit") || text.includes("does"))) {
    reply = "The free AI Audit works in 3 quick steps:\n\n1. Select your industry & team size.\n2. Describe your main manual process or bottleneck.\n3. Get a customized, instant AI Implementation Roadmap showing exact tool ideas & before/after workflows!";
  } else if (text.includes("help") || text.includes("do") || text.includes("offer")) {
    reply = "We help businesses identify, build, and deploy custom AI solutions — from smart customer assistants to automated document tools. The free audit is the best place to start!";
  } else if (["cricket", "batsman", "weather", "movie", "song", "game"].some((w) => text.includes(w))) {
    reply = "That's an interesting topic! While I specialize in business AI and workflow automation rather than general trivia, I'd love to help you discover how AI can save your business time. Ready to check out the free audit?";
  } else if (["yes", "start", "begin", "sure", "go ahead", "let's do it", "i want the audit"].some((w) => text.includes(w))) {
    reply = "Awesome! 🚀 Let me take you right to the free AI Audit.";
  } else {
    reply = "Thanks for sharing! That sounds like a process where AI automation can save significant time. Our free audit will analyze this and give you concrete recommendations. Ready to try it?";
  }

  return Promise.resolve({
    session_id: payload.session_id,
    reply: reply,
    suggested_replies: suggestions,
  });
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
  async auditAssistantChat(payload) {
    try {
      return await _post("/api/v1/audit-assistant/chat", payload);
    } catch (err) {
      console.warn("Backend API call failed, falling back to client assistant logic:", err);
      return getLocalAssistantReply(payload);
    }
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