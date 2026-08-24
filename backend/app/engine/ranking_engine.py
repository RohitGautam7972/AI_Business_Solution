"""
Multi-Criteria AI Opportunity Ranking Engine.

Formula:
  solution_score = (
      0.35 * problem_match
    + 0.20 * industry_match
    + 0.15 * frequency_match
    + 0.15 * data_availability
    + 0.10 * complexity_fit
    + 0.05 * expected_impact
  )
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
from app.schemas import AuditRequest, Industry, SolutionCategory


class RankedSolution:
    def __init__(
        self,
        solution_id: str,
        title: str,
        category: SolutionCategory,
        problem_addressed: str,
        how_it_works: str,
        estimated_hours_saved_weekly: int,
        estimated_cost_saved_weekly_inr: int,
        raw_score: float,
        fit_label: str,
        fit_score_num: int,
    ):
        self.solution_id = solution_id
        self.title = title
        self.category = category
        self.problem_addressed = problem_addressed
        self.how_it_works = how_it_works
        self.estimated_hours_saved_weekly = estimated_hours_saved_weekly
        self.estimated_cost_saved_weekly_inr = estimated_cost_saved_weekly_inr
        self.raw_score = raw_score
        self.fit_label = fit_label
        self.fit_score_num = fit_score_num


def calculate_solution_score(
    solution: Dict[str, Any],
    payload: AuditRequest,
    rag_retrieval_score: float = 0.5,
) -> Tuple[float, int, str]:
    """Calculate multi-criteria fit score (0.0 to 1.0) and human-readable fit label."""
    # 1. Problem match score (weight 0.35)
    problem_match = min(1.0, max(0.2, rag_retrieval_score * 1.5))
    
    # 2. Industry match score (weight 0.20)
    best_for = solution.get("best_for", [])
    ind_str = payload.industry.value if isinstance(payload.industry, Industry) else str(payload.industry)
    industry_match = 1.0 if ind_str in best_for else 0.2

    # 3. Frequency match score (weight 0.15)
    task_count = len(payload.repetitive_tasks) + len(payload.common_customer_questions)
    frequency_match = min(1.0, 0.4 + (task_count * 0.15))

    # 4. Data availability score (weight 0.15)
    req_data = solution.get("required_data", [])
    data_availability = 0.85 if len(req_data) <= 3 else 0.65

    # 5. Complexity fit score (weight 0.10)
    complexity = solution.get("complexity", "medium").lower()
    if payload.team_size <= 5:
        complexity_fit = 1.0 if complexity == "low" else (0.75 if complexity == "medium" else 0.4)
    elif payload.team_size <= 50:
        complexity_fit = 1.0 if complexity in ["low", "medium"] else 0.7
    else:
        complexity_fit = 0.9

    # 6. Expected impact score (weight 0.05)
    cat = solution.get("category", "Quick Win")
    expected_impact = 0.95 if cat == "High Impact" else (0.85 if cat == "Workflow Automation" else 0.75)

    final_score = (
        0.35 * problem_match
        + 0.20 * industry_match
        + 0.15 * frequency_match
        + 0.15 * data_availability
        + 0.10 * complexity_fit
        + 0.05 * expected_impact
    )

    score_num = int(round(final_score * 100))
    score_num = max(60, min(98, score_num))  # Keep in realistic range (60-98)

    if score_num >= 85:
        label = f"High Fit ({score_num}/100)"
    elif score_num >= 75:
        label = f"Strong Fit ({score_num}/100)"
    else:
        label = f"Moderate Fit ({score_num}/100)"

    return final_score, score_num, label


def rank_candidates(
    candidates: List[Dict[str, Any]],
    payload: AuditRequest,
) -> List[RankedSolution]:
    """Score, rank, and map RAG candidate solutions into structured RankedSolution objects."""
    ranked = []

    for item in candidates:
        sol_data = item.get("raw_object", item)
        rag_score = item.get("score", 0.5)

        raw_score, score_num, label = calculate_solution_score(sol_data, payload, rag_score)

        # Estimate savings
        hours_saved = 6 if sol_data.get("complexity") == "low" else (8 if sol_data.get("category") == "Workflow Automation" else 10)
        cost_saved = hours_saved * 450 * payload.team_size  # INR framing estimate

        cat_str = sol_data.get("category", "Quick Win")
        try:
            category_enum = SolutionCategory(cat_str)
        except ValueError:
            category_enum = SolutionCategory.quick_win

        problems = sol_data.get("problem", ["Repetitive operational bottleneck"])
        prob_desc = problems[0].capitalize() if isinstance(problems, list) and problems else str(problems)

        how_works_list = sol_data.get("how_it_works", [])
        how_works_str = " ".join(how_works_list) if isinstance(how_works_list, list) else str(how_works_list)

        # Title cleaned: No bracket score appended directly to the title string
        clean_title = sol_data.get("solution_name", "Custom AI Assistant")

        ranked.append(
            RankedSolution(
                solution_id=sol_data.get("solution_id", "SOL_GENERIC"),
                title=clean_title,
                category=category_enum,
                problem_addressed=prob_desc,
                how_it_works=how_works_str,
                estimated_hours_saved_weekly=hours_saved,
                estimated_cost_saved_weekly_inr=min(15000, max(2000, cost_saved)),
                raw_score=raw_score,
                fit_label=label,
                fit_score_num=score_num,
            )
        )

    ranked.sort(key=lambda x: x.raw_score, reverse=True)
    return ranked