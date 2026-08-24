"""
Engine B — Interactive Micro-Demo Agents & AI Audit Assistant Endpoints.
"""

from __future__ import annotations

from fastapi import APIRouter
from app.engine.graph import run_demo_turn, run_audit_assistant_turn
from app.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/api/v1", tags=["assistant"])


@router.post("/demo/chat", response_model=ChatResponse)
async def demo_chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Single turn of an industry-specific interactive demo agent (Engine B)."""
    return await run_demo_turn(payload)


@router.post("/audit-assistant/chat", response_model=ChatResponse)
async def audit_assistant_chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Single turn with the dedicated AI Audit Conversion Assistant copilot."""
    print("!!!!!!!!!! CHAT ENDPOINT HIT !!!!!!!!!!", flush=True)
    print("PAYLOAD:", payload.model_dump(), flush=True)
    return await run_audit_assistant_turn(payload)






    """Single turn with the dedicated AI Audit Conversion Assistant copilot."""
    return await run_audit_assistant_turn(payload)
