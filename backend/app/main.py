"""
FastAPI Server Entrypoint — AI Business Solutions Engine.

Endpoints:
  POST /api/v1/audit/generate      — Engine A: evaluates business inputs & computes ranked AI roadmap.
  POST /api/v1/demo/chat           — Engine B: turn-based interactive micro-demo agent.
  POST /api/v1/audit-assistant/chat — Dedicated 3-Layer RAG AI Audit Conversion Assistant copilot.
  POST /api/v1/leads               — Captures lead submissions (Supabase if configured, else local JSON file).
  GET  /api/v1/health              — Liveness check.

Run locally:
  uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.audit import router as audit_router
from app.api.assistant import router as assistant_router
from app.api.leads import router as leads_router

app = FastAPI(
    title="AI Business Solutions Engine API",
    description="Backend for the AI-powered audit wizard, live micro-demo agents, 3-layer RAG copilot, and lead capture.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers
app.include_router(audit_router)
app.include_router(assistant_router)
app.include_router(leads_router)


def _supabase_configured() -> bool:
    return bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"))


@app.get("/api/v1/health", tags=["meta"])
async def health() -> dict:
    return {
        "status": "ok",
        "llm_configured": bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")),
        "supabase_configured": _supabase_configured(),
        "version": "2.0.0",
    }