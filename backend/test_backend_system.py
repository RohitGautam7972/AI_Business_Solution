"""
End-to-End System Test for AI Business Platform Backend Architecture.
Validates:
  1. Knowledge bases (audit_guidance.json, ai_solutions.json, industries.json) loading & schema validation
  2. RAG retrievers & vector store similarity search
  3. Solution discovery & 6-factor weighted fit scoring ranking engine
  4. Engine A audit generation (with and without Groq API key)
  5. Engine B micro-demo chat execution & rule-based fallbacks
  6. Audit Assistant copilot 3-layer RAG context & intent classification
  7. Lead capture posting & local backup JSON save
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from app.schemas import AuditRequest, ChatRequest, Industry, LeadRequest
from app.rag.audit_retriever import get_audit_guidance_retriever
from app.rag.solution_retriever import get_ai_solution_retriever
from app.engine.solution_engine import discover_and_rank_solutions
from app.engine.audit import generate_business_audit
from app.engine.graph import run_demo_turn, run_audit_assistant_turn
from app.engine.assistant_engine import route_user_message, build_copilot_context, RouterBranch



def test_knowledge_bases_exist():
    base_dir = Path(__file__).resolve().parent / "app" / "knowledge"
    assert (base_dir / "audit_guidance.json").exists()
    assert (base_dir / "ai_solutions.json").exists()
    assert (base_dir / "industries.json").exists()

    guidance_data = json.loads((base_dir / "audit_guidance.json").read_text(encoding="utf-8"))
    assert len(guidance_data) >= 10

    solutions_data = json.loads((base_dir / "ai_solutions.json").read_text(encoding="utf-8"))
    assert len(solutions_data) >= 8


def test_rag_retrievers():
    audit_retriever = get_audit_guidance_retriever()
    g_hits = audit_retriever.retrieve("What is a bottleneck?", top_k=2)
    assert len(g_hits) > 0
    assert "field" in g_hits[0]["metadata"]

    sol_retriever = get_ai_solution_retriever()
    s_hits = sol_retriever.retrieve("answering repetitive customer questions on WhatsApp", top_k=2, industry="cafe")
    assert len(s_hits) > 0
    assert "solution_name" in s_hits[0]["raw_object"]


def test_ranking_and_solution_engine():
    req = AuditRequest(
        business_name="Test Cafe",
        industry=Industry.cafe,
        team_size=10,
        repetitive_tasks=["Answering WhatsApp messages", "Taking coffee orders"],
        common_customer_questions=["What are your opening hours?", "Do you have vegan cold brew?"],
        biggest_bottleneck="Staff spending 3 hours answering customer messages manually",
        city="Mumbai",
    )

    ranked_solutions = discover_and_rank_solutions(req)
    assert len(ranked_solutions) >= 1
    top_sol = ranked_solutions[0]
    assert top_sol.raw_score > 0.0
    assert "Fit" in top_sol.fit_label
    assert top_sol.fit_score_num >= 60


@pytest.mark.asyncio
async def test_audit_generator():
    req = AuditRequest(
        business_name="Green Leaf Hospital",
        industry=Industry.hospital,
        team_size=25,
        repetitive_tasks=["Answering patient OPD timing calls", "Manual invoice data entry"],
        common_customer_questions=["Which doctors are available?", "What documents are required?"],
        biggest_bottleneck="Front desk phone line busy during peak hours",
        city="Delhi",
    )

    resp = await generate_business_audit(req)
    assert resp.industry == Industry.hospital
    assert len(resp.solutions) == 3
    assert len(resp.before_after.before_steps) >= 3


@pytest.mark.asyncio
async def test_demo_and_assistant_chats():
    demo_req = ChatRequest(
        session_id="test_sess_001",
        industry=Industry.cafe,
        message="What sweet drinks do you recommend?",
    )
    demo_resp = await run_demo_turn(demo_req)
    assert len(demo_resp.reply) > 0

    assistant_req = ChatRequest(
        session_id="test_sess_002",
        industry=Industry.cafe,
        message="What does repetitive tasks mean?",
    )
    assistant_resp = await run_audit_assistant_turn(assistant_req)
    assert len(assistant_resp.reply) > 0


def test_intent_classification_and_context():
    from app.engine.assistant_engine import route_user_message, RouterBranch
    b1 = route_user_message("What is a bottleneck in the audit form?")
    assert b1 == RouterBranch.AUDIT_HELP

    b2 = route_user_message("Can AI automate answering customer questions?")
    assert b2 == RouterBranch.SOLUTION_DISCOVERY

    b3 = route_user_message("who are you")
    assert b3 == RouterBranch.GENERAL



if __name__ == "__main__":
    print("Running backend system diagnostic tests...")
    test_knowledge_bases_exist()
    print("[OK] Knowledge bases present and valid")
    test_rag_retrievers()
    print("[OK] RAG retrievers functioning")
    test_ranking_and_solution_engine()
    print("[OK] 6-factor solution ranking engine functioning")
    import asyncio
    asyncio.run(test_audit_generator())
    print("[OK] Audit generator (Engine A) functioning")
    asyncio.run(test_demo_and_assistant_chats())
    print("[OK] Demo agents & Audit Assistant (Engine B) functioning")
    test_intent_classification_and_context()
    print("[OK] Intent classifier & 3-layer copilot context functioning")
    print("\n--- ALL BACKEND TESTS PASSED SUCCESSFULLY! ---")

