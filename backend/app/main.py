"""
FastAPI Server Entrypoint — AI Business Solutions Engine.

Endpoints:
  POST /api/v1/audit/generate  — Engine A: evaluates business inputs, returns a structured roadmap.
  POST /api/v1/demo/chat       — Engine B: turn-based interactive micro-demo agent.
  POST /api/v1/leads           — Captures contact details (Supabase if configured, else local JSON file).
  GET  /api/v1/health          — Liveness check.

Run locally:
  uvicorn app.main:app --reload --port 8000

Auto-generated docs available at /docs once running.
"""

from __future__ import annotations

from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import json
import os
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.engine.audit import generate_business_audit
from app.engine.graph import run_demo_turn, run_audit_assistant_turn
from app.schemas import (
    AuditRequest,
    AuditResponse,
    ChatRequest,
    ChatResponse,
    LeadRequest,
    LeadResponse,
)

app = FastAPI(
    title="AI Business Solutions Engine API",
    description="Backend for the AI-powered audit wizard, live micro-demo agents, and lead capture.",
    version="1.0.0",
)

# CORS: wide open for the demo/sales-tool use case. Tighten allow_origins
# to your deployed frontend domain(s) before going to production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------

def _supabase_configured() -> bool:
    """Check if Supabase credentials are path-accessible."""
    return bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"))


def _save_locally(record: dict) -> None:
    _LOCAL_LEADS_FILE = Path(__file__).resolve().parent.parent / "leads.local.json"
    existing = []
    if _LOCAL_LEADS_FILE.exists():
        try:
            existing = json.loads(_LOCAL_LEADS_FILE.read_text())
        except json.JSONDecodeError:
            existing = []
    existing.append(record)
    _LOCAL_LEADS_FILE.write_text(json.dumps(existing, indent=2))


def _save_to_supabase(record: dict) -> None:
    from supabase import create_client

    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_KEY"]
    
    client = create_client(url, key)
    res = client.table("leads").insert(record).execute()
    print(f"--- [DEBUG] Supabase Response: {res} ---")


# --------------------------------------------------------------------------
# Engine A — Audit Wizard
# --------------------------------------------------------------------------

@app.post("/api/v1/audit/generate", response_model=AuditResponse, tags=["audit"])
async def audit_endpoint(payload: AuditRequest) -> AuditResponse:
    """Evaluate a business profile and return a structured AI opportunity audit."""
    return await generate_business_audit(payload)


# --------------------------------------------------------------------------
# Engine B — Live Micro-Demo Agents
# --------------------------------------------------------------------------

@app.post("/api/v1/demo/chat", response_model=ChatResponse, tags=["demo"])
async def demo_chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Single turn of an industry-specific interactive demo agent."""
    return await run_demo_turn(payload)


@app.post("/api/v1/audit-assistant/chat", response_model=ChatResponse, tags=["audit-assistant"])
async def audit_assistant_chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Single turn with the dedicated AI Audit Conversion Assistant."""
    return await run_audit_assistant_turn(payload)


# --------------------------------------------------------------------------
# Lead capture
# --------------------------------------------------------------------------

@app.post("/api/v1/leads", response_model=LeadResponse, tags=["leads"])
async def leads_endpoint(payload: LeadRequest) -> LeadResponse:
    lead_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    
    record = payload.model_dump(mode="json")
    record["id"] = lead_id
    record["received_at"] = now.isoformat()

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    print(f"\n--- [DEBUG] Incoming Lead Submission ---")
    print(f"SUPABASE_URL present: {bool(supabase_url)}")
    print(f"SUPABASE_KEY present: {bool(supabase_key)}")

    storage = "local"
    error_msg = None

    if supabase_url and supabase_key:
        try:
            _save_to_supabase(record)
            storage = "supabase"
            print("--- [DEBUG] Successfully written to Supabase! ---")
        except Exception as exc:
            print(f"--- [DEBUG ERROR] Supabase write failed: {exc} ---")
            # Save locally as backup so lead data is never lost
            _save_locally(record)
            storage = "local"
            error_msg = str(exc)
    else:
        print("--- [DEBUG] Missing Supabase keys in environment. Saving locally... ---")
        _save_locally(record)

    return LeadResponse(
        id=lead_id,
        received=True,
        storage=storage,
        received_at=now,
        error_message=error_msg,
    )


# --------------------------------------------------------------------------
# Health check
# --------------------------------------------------------------------------

@app.get("/api/v1/health", tags=["meta"])
async def health() -> dict:
    return {
        "status": "ok",
        "llm_configured": bool(os.getenv("GROQ_API_KEY")),
        "supabase_configured": _supabase_configured(),
    }