"""
Test User Transcript Queries against the 3-Branch LLM Router Pipeline.
"""

from __future__ import annotations

import asyncio
from app.schemas import ChatRequest, Industry
from app.engine.assistant_engine import route_user_message, RouterBranch
from app.engine.graph import run_audit_assistant_turn


async def test_transcript_queries():
    test_cases = [
        ("hi", RouterBranch.GENERAL),
        ("what is this audit about and how it works here", RouterBranch.GENERAL),
        ("who you are and what is the capital of india", RouterBranch.GENERAL),
        ("what is happening here", RouterBranch.GENERAL),
        ("what is going here", RouterBranch.GENERAL),
        ("why am i here", RouterBranch.GENERAL),
        ("who are you", RouterBranch.GENERAL),
        ("what do you do here tell me", RouterBranch.GENERAL),
        ("what are the benefits of this audits", RouterBranch.GENERAL),
        ("what is a bottleneck", RouterBranch.AUDIT_HELP),
        ("can AI automate answering customer questions", RouterBranch.SOLUTION_DISCOVERY),
    ]

    print("--- TESTING 3-BRANCH LLM ROUTER PIPELINE ---")
    for idx, (query, expected_branch) in enumerate(test_cases, 1):
        detected_branch = route_user_message(query)
        print(f"[{idx}/{len(test_cases)}] Query: '{query}'")
        print(f"  Routed Branch: {detected_branch.value} (Expected: {expected_branch.value})")
        assert detected_branch == expected_branch, f"Branch mismatch for query: '{query}'"

        req = ChatRequest(session_id="test_conv", industry=Industry.cafe, message=query)
        resp = await run_audit_assistant_turn(req)
        clean_preview = resp.reply[:120].encode('ascii', 'ignore').decode('ascii').replace('\n', ' ')
        print(f"  Response Preview: {clean_preview}...\n")

    print("--- ALL 3-BRANCH LLM ROUTER TESTS PASSED SUCCESSFULLY! ---")


if __name__ == "__main__":
    asyncio.run(test_transcript_queries())
