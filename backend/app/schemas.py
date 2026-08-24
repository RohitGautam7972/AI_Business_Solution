"""
Pydantic v2 schemas shared across the API layer and the two engines.

Engine A (audit.py) returns AuditResponse.
Engine B (graph.py) consumes ChatRequest / returns ChatResponse.
"""

from __future__ import annotations

from enum import Enum
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------

class Industry(str, Enum):
    cafe = "cafe"
    restaurant = "restaurant"
    hospital = "hospital"
    hotel = "hotel"
    hr = "hr"
    retail = "retail"
    real_estate = "real_estate"
    education = "education"
    other = "other"


class SolutionCategory(str, Enum):
    quick_win = "Quick Win"
    high_impact = "High Impact"
    workflow_automation = "Workflow Automation"


# --------------------------------------------------------------------------
# Engine A — Audit Wizard
# --------------------------------------------------------------------------

class AuditRequest(BaseModel):
    business_name: Optional[str] = Field(None, description="Name of the business, if provided")
    # FIX: this field was missing entirely. The frontend already sends
    # session_id on /api/v1/audit/generate, but Pydantic v2 silently drops
    # unknown fields (default extra="ignore"), so `payload.session_id`
    # never existed and every audit fell back to caching under the literal
    # string "default_session" in app/engine/audit.py. That key never
    # matches the real session_id the Audit Assistant chat sends later
    # (e.g. "sess_12345" / "sess_12345_audit_assistant"), so the chatbot
    # could never find the freshly generated audit -- for ANY industry.
    session_id: Optional[str] = Field(
        None,
        description=(
            "Frontend session id (getOrCreateSessionId()) sent so the generated "
            "audit can be cached under the same key the Audit Assistant chatbot "
            "looks up later. Without this, generate and chat can never sync."
        ),
    )
    industry: Industry
    team_size: int = Field(..., ge=1, le=100000, description="Number of employees")
    repetitive_tasks: List[str] = Field(
        default_factory=list, description="Top repetitive tasks employees perform"
    )
    common_customer_questions: List[str] = Field(
        default_factory=list, description="Frequently asked customer questions"
    )
    biggest_bottleneck: Optional[str] = Field(
        None, description="What is currently difficult or time-consuming"
    )
    city: Optional[str] = Field(None, description="Business location, for localized framing")

    @field_validator("repetitive_tasks", "common_customer_questions", mode="before")
    @classmethod
    def _drop_blank_entries(cls, value):
        if value is None:
            return []
        return [item.strip() for item in value if item and item.strip()]


class AISolution(BaseModel):
    title: str = Field(description="Name of the AI opportunity")
    category: SolutionCategory = Field(description="Quick Win | High Impact | Workflow Automation")
    problem_addressed: str = Field(description="The specific pain point this solves")
    how_it_works: str = Field(description="Plain-language explanation of the mechanism")
    estimated_hours_saved_weekly: int = Field(ge=0, le=200)
    estimated_cost_saved_weekly_inr: int = Field(
        ge=0, description="Rough weekly cost saved in INR, for local framing"
    )


class AuditResponse(BaseModel):
    industry: Industry
    executive_summary: str
    solutions: List[AISolution]
    recommended_demo: str = Field(
        description="Which demo agent (industry key) the wizard should route the visitor to"
    )
    before_after: "BeforeAfter"


class BeforeAfter(BaseModel):
    before_steps: List[str]
    after_steps: List[str]


AuditResponse.model_rebuild()


# --------------------------------------------------------------------------
# Engine B — Live Micro-Demo Agents (LangGraph)
# --------------------------------------------------------------------------

class AuditContext(BaseModel):
    page: Optional[str] = "audit"
    step: Optional[int] = 1
    current_field: Optional[str] = None
    current_question: Optional[str] = None
    audit_status: Optional[str] = "in_progress"
    # FIX: this field was missing. The frontend's getCurrentAuditContext()
    # sends the full generated audit as audit_context.audit_result on every
    # chat turn -- this is meant to be the primary, most reliable source of
    # truth (no session-cache dependency needed at all). Without declaring
    # it here, Pydantic silently dropped it on every request, so
    # handle_audit_assistant_message's `getattr(ctx, "audit_result", None)`
    # was always None and execution fell through to the session cache path.
    audit_result: Optional[Dict[str, Any]] = None
    answers: Optional[Dict[str, Any]] = None


class ChatRequest(BaseModel):
    session_id: str = Field(description="Stable id for LangGraph MemorySaver thread continuity")
    industry: Industry
    message: str = Field(min_length=1, max_length=2000)
    audit_context: Optional[AuditContext] = None


AuditContext.model_rebuild()
ChatRequest.model_rebuild()


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    suggested_replies: List[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Lead capture
# --------------------------------------------------------------------------

class LeadRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    business_name: Optional[str] = None
    phone: Optional[str] = Field(None, max_length=30)
    email: Optional[str] = Field(None, max_length=200)
    industry: Optional[Industry] = None
    message: Optional[str] = Field(None, max_length=2000)
    audit_snapshot: Optional[AuditResponse] = None


class LeadResponse(BaseModel):
    id: str
    received: bool = True
    storage: str = Field(
        description="Where the lead was saved: 'supabase' or 'local'."
    )
    received_at: datetime
    error_message: Optional[str] = Field(
        default=None,
        description="Optional saved error message if Supabase write failed and local fallback was used.",
    )