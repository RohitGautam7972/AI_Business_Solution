"""
Pydantic v2 schemas shared across the API layer and the two engines.

Engine A (audit.py) returns AuditResponse.
Engine B (graph.py) consumes ChatRequest / returns ChatResponse.
"""

from __future__ import annotations

from enum import Enum
from datetime import datetime
from typing import List, Optional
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

class ChatRequest(BaseModel):
    session_id: str = Field(description="Stable id for LangGraph MemorySaver thread continuity")
    industry: Industry
    message: str = Field(min_length=1, max_length=2000)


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
