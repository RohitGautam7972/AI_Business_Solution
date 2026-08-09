"""
Tools for the dedicated AI Audit Conversion Assistant.

Kept in their own file, separate from business_tools.py (which belongs to
the independent per-industry demo agents in engine/graph.py). The audit
assistant must stay architecturally independent — see AGENT SPEC section 14
("Independence") — so it must not import or share state with business_tools.

These tools exist so the assistant gives *consistent, grounded* answers
about the audit process itself, instead of improvising an explanation (and
possibly a different one) every time a visitor asks the same question.
They never touch or infer the visitor's actual business data — see spec
section 8 ("Do not invent business information").
"""

from __future__ import annotations

from langchain_core.tools import tool


# --------------------------------------------------------------------------
# Glossary — plain-language definitions of the audit's own vocabulary.
# The assistant should call this instead of freestyling a definition, so the
# same term is always explained the same way (spec section 7).
# --------------------------------------------------------------------------

_AUDIT_GLOSSARY = {
    "repetitive tasks": (
        "Tasks your team does over and over in the same way — like manually "
        "entering data, reviewing similar documents, sending the same kind of "
        "email, writing reports, or answering the same customer questions."
    ),
    "repetitive processes": (
        "Same as 'repetitive tasks' — anything your team repeats often enough "
        "that a pattern could be automated or assisted."
    ),
    "bottleneck": (
        "Whatever currently slows your business down the most — a step "
        "everything else has to wait on, or a task that eats up "
        "disproportionate time or attention."
    ),
    "common customer questions": (
        "The questions customers or clients ask you again and again — things "
        "like hours, pricing, availability, or how something works."
    ),
    "team size": (
        "Roughly how many people work at the business, including yourself. "
        "A rough number is fine — it just helps size the recommendation."
    ),
    "quick win": (
        "A category in your results: something small, fast, and low-effort to "
        "set up, with a fairly immediate payoff."
    ),
    "high impact": (
        "A category in your results: takes a bit more setup, but changes "
        "something meaningful about how the business runs."
    ),
    "workflow automation": (
        "A category in your results: removes a manual, repeated step from a "
        "process entirely rather than just assisting a human doing it."
    ),
}


@tool
def explain_audit_term(term: str) -> str:
    """Look up a plain-language definition for a term used in the AI Audit
    form (e.g. 'repetitive tasks', 'bottleneck', 'quick win', 'high impact',
    'workflow automation', 'team size'). Always prefer this over improvising
    a definition, so explanations stay consistent."""
    key = term.strip().lower()
    for glossary_term, definition in _AUDIT_GLOSSARY.items():
        if glossary_term in key or key in glossary_term:
            return definition
    return (
        f"'{term}' isn't a specific audit field — if it's from the form, "
        "describe it in your own words as best you can. The audit is meant "
        "to understand the current situation, not test you."
    )


# --------------------------------------------------------------------------
# Consistent next-step / CTA copy, so the assistant doesn't invent slightly
# different phrasing (or promises) each time it nudges toward an action.
# --------------------------------------------------------------------------

@tool
def get_audit_next_step(stage: str) -> str:
    """Get the correct next action to recommend, given the visitor's current
    stage. `stage` must be one of: 'not_started', 'in_progress', 'completed'."""
    stage = stage.strip().lower()
    if stage == "not_started":
        return (
            "Recommend starting the free AI Audit now. It only takes a few "
            "questions about their business and current processes."
        )
    if stage == "in_progress":
        return (
            "They're already filling out the audit. Help them understand "
            "whatever question they're stuck on, then encourage them to "
            "finish — do not restart or repeat the audit conversationally."
        )
    if stage == "completed":
        return (
            "Congratulate them briefly, then offer to connect them with the "
            "team to discuss the opportunities found. Do not pressure them — "
            "offer 'Connect With Team' or 'Maybe later'."
        )
    return "Ask the visitor whether they've started the audit yet, so you can guide them correctly."


ALL_AUDIT_ASSISTANT_TOOLS = [explain_audit_term, get_audit_next_step]