"""
Final Acceptance Test Suite for AI Business Audit Platform.
Validates the complete conversation flow, live form-context awareness, RAG lookups, and Demo Assistant independence.
"""

from __future__ import annotations

import sys
import asyncio

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.schemas import ChatRequest, Industry, AuditContext
from app.engine.graph import run_audit_assistant_turn, run_demo_turn


def clean_print(text: str):
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", "ignore").decode("ascii"))


async def run_final_acceptance_tests():
    session_id = "test_acceptance_session"

    clean_print("==================================================")
    clean_print("RUNNING FINAL ACCEPTANCE TEST SUITE")
    clean_print("==================================================")

    # 1. User opens Audit Assistant
    req1 = ChatRequest(
        session_id=session_id,
        industry=Industry.cafe,
        message="hi",
        audit_context=AuditContext(step=1, current_field="industry")
    )
    res1 = await run_audit_assistant_turn(req1)
    clean_print(f"\n[Step 1] User: 'hi'\nAssistant: {res1.reply[:100]}...")
    assert "Assistant" in res1.reply or "audit" in res1.reply.lower() or "hi" in res1.reply.lower()

    # 2. User is on "repetitive_tasks" and asks "what do I do here?"
    ctx_rep = AuditContext(
        step=3,
        current_field="repetitive_tasks",
        current_question="Top repetitive tasks your team does",
        answers={"industry": "cafe", "team_size": 5}
    )
    req2 = ChatRequest(session_id=session_id, industry=Industry.cafe, message="what do I do here?", audit_context=ctx_rep)
    res2 = await run_audit_assistant_turn(req2)
    clean_print(f"\n[Step 2] User: 'what do I do here?' (on repetitive_tasks)\nAssistant: {res2.reply}")
    assert "repetitive" in res2.reply.lower() or "tasks" in res2.reply.lower()

    # 3. User asks "give me an example for a cafe"
    req3 = ChatRequest(session_id=session_id, industry=Industry.cafe, message="give me an example for a cafe", audit_context=ctx_rep)
    res3 = await run_audit_assistant_turn(req3)
    clean_print(f"\n[Step 3] User: 'give me an example for a cafe'\nAssistant: {res3.reply}")
    assert "whatsapp" in res3.reply.lower() or "cafe" in res3.reply.lower() or "menu" in res3.reply.lower()

    # 4. User asks "what AI can help with this?"
    req4 = ChatRequest(session_id=session_id, industry=Industry.cafe, message="what AI can help with this?", audit_context=ctx_rep)
    res4 = await run_audit_assistant_turn(req4)
    clean_print(f"\n[Step 4] User: 'what AI can help with this?'\nAssistant: {res4.reply}")
    assert "assistant" in res4.reply.lower() or "quick win" in res4.reply.lower() or "ai" in res4.reply.lower()

    # 5. User asks "how would it work?"
    req5 = ChatRequest(session_id=session_id, industry=Industry.cafe, message="how would it work?", audit_context=ctx_rep)
    res5 = await run_audit_assistant_turn(req5)
    clean_print(f"\n[Step 5] User: 'how would it work?'\nAssistant: {res5.reply}")
    assert "work" in res5.reply.lower() or "documents" in res5.reply.lower() or "knowledge" in res5.reply.lower()

    # 6. User moves to "biggest_bottleneck" and asks "what do I write?"
    ctx_btn = AuditContext(
        step=3,
        current_field="biggest_bottleneck",
        current_question="What is your biggest bottleneck?",
        answers={"industry": "cafe", "team_size": 5}
    )
    req6 = ChatRequest(session_id=session_id, industry=Industry.cafe, message="what do I write?", audit_context=ctx_btn)
    res6 = await run_audit_assistant_turn(req6)
    clean_print(f"\n[Step 6] User: 'what do I write?' (on biggest_bottleneck)\nAssistant: {res6.reply}")
    assert "bottleneck" in res6.reply.lower() or "delay" in res6.reply.lower()

    # 7. User asks "give me an example for my cafe" (on bottleneck)
    req7 = ChatRequest(session_id=session_id, industry=Industry.cafe, message="give me an example for my cafe", audit_context=ctx_btn)
    res7 = await run_audit_assistant_turn(req7)
    clean_print(f"\n[Step 7] User: 'give me an example for my cafe' (on bottleneck)\nAssistant: {res7.reply}")
    assert "bottleneck" in res7.reply.lower() or "delay" in res7.reply.lower() or "whatsapp" in res7.reply.lower()

    # 8. User asks "What is my business?"
    req8 = ChatRequest(session_id=session_id, industry=Industry.cafe, message="What is my business?", audit_context=ctx_btn)
    res8 = await run_audit_assistant_turn(req8)
    clean_print(f"\n[Step 8] User: 'What is my business?'\nAssistant: {res8.reply}")
    assert "cafe" in res8.reply.lower()

    # 9. User asks "Who is the president of India?"
    req9 = ChatRequest(session_id=session_id, industry=Industry.cafe, message="Who is the president of India?", audit_context=ctx_btn)
    res9 = await run_audit_assistant_turn(req9)
    clean_print(f"\n[Step 9] User: 'Who is the president of India?'\nAssistant: {res9.reply}")
    assert "murmu" in res9.reply.lower() or "president" in res9.reply.lower()

    # 10. Switch to Demo Assistant and verify independent micro-demo turn
    req10 = ChatRequest(session_id="demo_session_1", industry=Industry.cafe, message="Do you have iced mocha?")
    res10 = await run_demo_turn(req10)
    clean_print(f"\n[Step 10] Demo Assistant Turn (Cafe)\nUser: 'Do you have iced mocha?'\nDemo Assistant: {res10.reply}")
    assert "mocha" in res10.reply.lower() or "iced" in res10.reply.lower() or "menu" in res10.reply.lower() or "yes" in res10.reply.lower()

    clean_print("\n==================================================")
    clean_print("FINAL ACCEPTANCE TEST SUITE PASSED SUCCESSFULLY! ALL 10 STEPS VERIFIED.")
    clean_print("==================================================")


if __name__ == "__main__":
    asyncio.run(run_final_acceptance_tests())
