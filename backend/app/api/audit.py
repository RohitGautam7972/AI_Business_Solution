"""
Engine A — Audit Generator API Endpoint.
"""

from __future__ import annotations

from fastapi import APIRouter
from app.engine.audit import generate_business_audit
from app.schemas import AuditRequest, AuditResponse

router = APIRouter(prefix="/api/v1/audit", tags=["audit"])


@router.post("/generate", response_model=AuditResponse)
async def audit_endpoint(payload: AuditRequest) -> AuditResponse:
    """Evaluate a business profile and return a structured AI opportunity audit."""
    return await generate_business_audit(payload)
