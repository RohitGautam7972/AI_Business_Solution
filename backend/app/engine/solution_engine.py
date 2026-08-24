"""
Solution Retrieval & Extraction Engine.
"""

from __future__ import annotations

from typing import List
from app.engine.ranking_engine import rank_candidates, RankedSolution
from app.rag.solution_retriever import get_ai_solution_retriever
from app.schemas import AuditRequest, SolutionCategory


def extract_problem_query(payload: AuditRequest) -> str:
    """Extract a search query string from audit request problems."""
    query_parts = []
    
    if payload.repetitive_tasks:
        query_parts.append(" ".join(payload.repetitive_tasks))
    if payload.common_customer_questions:
        query_parts.append(" ".join(payload.common_customer_questions))
    if payload.biggest_bottleneck:
        query_parts.append(payload.biggest_bottleneck)

    if not query_parts:
        return f"{payload.industry.value} operational automation customer support FAQ"
        
    return " ".join(query_parts)


def discover_and_rank_solutions(payload: AuditRequest) -> List[RankedSolution]:
    """Retrieve candidate AI solutions from RAG catalog and rank them using the scoring engine."""
    retriever = get_ai_solution_retriever()
    query = extract_problem_query(payload)
    
    ind_str = payload.industry.value if hasattr(payload.industry, "value") else str(payload.industry)
    raw_candidates = retriever.retrieve(query=query, top_k=6, industry=ind_str)
    
    ranked_solutions = rank_candidates(raw_candidates, payload)
    
    # Ensure diverse solution categories: 1 Quick Win, 1 High Impact, 1 Workflow Automation
    final_selection: List[RankedSolution] = []
    seen_categories = set()

    for sol in ranked_solutions:
        if sol.category not in seen_categories:
            final_selection.append(sol)
            seen_categories.add(sol.category)
            if len(final_selection) == 3:
                break

    return final_selection
