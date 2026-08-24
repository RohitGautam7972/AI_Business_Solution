"""
Audit Assistant Copilot -- Form-Aware LLM Router & Selective-RAG Pipeline.

    FRONTEND AUDIT FORM
            |  (current field/question/industry/answers)
            v
    AUDIT ASSISTANT UI -- audit_context --> BACKEND /api/v1/audit-assistant/chat
            |
            v
       LLM ROUTER  (classify_message) -- uses: message + current form context + recent turns
            |
   +-----------------------+-----------------------+
   v                                                v
AUDIT GUIDANCE RAG                     SOLUTION RAG + RANKING ENGINE
(field-aware exact lookup               (existing ranking_engine.rank_candidates,
 first, embeddings fallback)             never re-implemented here)
   |                                                |
   +-----------------------+-----------------------+
                            v
          FINAL LLM (or deterministic, data-driven composer if no LLM key)
                            v
                       ChatResponse
"""

from __future__ import annotations

import os
import re
import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from app.rag.audit_retriever import get_audit_guidance_retriever
from app.rag.solution_retriever import get_ai_solution_retriever
from app.schemas import AuditRequest, ChatRequest, ChatResponse, Industry
from langchain_core.prompts import ChatPromptTemplate
from app.engine.audit import SESSION_AUDIT_CACHE

# ==========================================================================
# 0. Router vocabulary & Data Formatters
# ==========================================================================

def format_audit_from_dict(audit_data: Dict[str, Any], business_name: str) -> str:
    """Formats structured audit JSON into a clean string for UI or Chat."""
    exec_summary = audit_data.get("executive_summary") or audit_data.get("summary", "")
    solutions = audit_data.get("solutions") or audit_data.get("opportunities", [])
    
    text = f"### Audit Complete: {business_name or 'Your Business'}\n\n"
    if exec_summary:
        text += f"{exec_summary}\n\n"
    
    if solutions:
        text += "#### Opportunities Found:\n\n"
        for sol in solutions:
            title = sol.get("title") or sol.get("solution_name", "")
            category = sol.get("category") or sol.get("type", "Opportunity")
            problem = sol.get("problem_addressed") or sol.get("problem", "")
            how = sol.get("how_it_works") or sol.get("solution", "")
            if isinstance(how, list):
                how = " ".join(how)
            
            hours = sol.get("estimated_hours_saved_weekly") or sol.get("time_saved", "")
            cost = sol.get("estimated_cost_saved_weekly_inr") or sol.get("money_saved", "")
            
            impact_str = ""
            if hours:
                impact_str += f"~{hours} hrs/week saved"
            if cost:
                impact_str += f" | ~₹{cost:,}/week saved" if isinstance(cost, (int, float)) else f" | {cost}"

            text += (
                f"**{title}** (`{category}`)\n"
                f"* **Problem:** {problem}\n"
                f"* **How it works:** {how}\n"
                f"* **Impact:** {impact_str.strip(' |')}\n\n"
            )
    return text.strip()


class RouterBranch(str, Enum):
    AUDIT_HELP = "AUDIT_HELP"
    SOLUTION_DISCOVERY = "SOLUTION_DISCOVERY"
    GENERAL = "GENERAL"


class RouterAction(str, Enum):
    platform_explanation = "platform_explanation"
    field_help = "field_help"
    definition = "definition"
    example = "example"
    solution_discovery = "solution_discovery"
    solution_explanation = "solution_explanation"
    navigation = "navigation"
    general = "general"


_ACTION_TO_BRANCH = {
    RouterAction.field_help: RouterBranch.AUDIT_HELP,
    RouterAction.definition: RouterBranch.AUDIT_HELP,
    RouterAction.example: RouterBranch.AUDIT_HELP,
    RouterAction.solution_discovery: RouterBranch.SOLUTION_DISCOVERY,
    RouterAction.solution_explanation: RouterBranch.SOLUTION_DISCOVERY,
    RouterAction.platform_explanation: RouterBranch.GENERAL,
    RouterAction.navigation: RouterBranch.GENERAL,
    RouterAction.general: RouterBranch.GENERAL,
}


@dataclass
class RouterDecision:
    domain: str
    action: RouterAction
    topic: Optional[str] = None
    needs_audit_rag: bool = False
    needs_solution_rag: bool = False
    use_current_field: bool = False
    use_conversation_history: bool = False

    @property
    def branch(self) -> RouterBranch:
        return _ACTION_TO_BRANCH[self.action]


# ==========================================================================
# 1. Conversation / session memory
# ==========================================================================

@dataclass
class _SessionMemory:
    history: List[Dict[str, str]] = field(default_factory=list)
    last_field: Optional[str] = None
    last_topic: Optional[str] = None
    last_solution_id: Optional[str] = None


_AUDIT_SESSIONS: Dict[str, _SessionMemory] = {}
_MAX_HISTORY_TURNS = 8


def _get_session(session_id: str) -> _SessionMemory:
    return _AUDIT_SESSIONS.setdefault(session_id or "anonymous", _SessionMemory())


def _remember_turn(session: _SessionMemory, role: str, content: str) -> None:
    session.history.append({"role": role, "content": content})
    if len(session.history) > _MAX_HISTORY_TURNS:
        session.history = session.history[-_MAX_HISTORY_TURNS:]


def _recent_history_text(session: _SessionMemory, turns: int = 4) -> str:
    if not session.history:
        return "None"
    recent = session.history[-turns:]
    return "\n".join(f"{t['role']}: {t['content']}" for t in recent)


# ==========================================================================
# 2. Pattern Groups
# ==========================================================================

_GREETINGS = {"hi", "hello", "hey", "hii", "hiii", "hi there", "hello there", "start", ""}

_WHO_ARE_YOU = ["who are you", "who you are", "what is your name", "what are you"]

_GENERAL_TRIVIA = [
    "president of india", "capital of india", "who is pm", "prime minister of india",
    "weather in", "cricket score", "who won", "capital of",
]

_BUSINESS_IDENTITY = [
    "what is my business", "what business", "my industry", "what industry did i select",
    "what's my business", "which industry", "business category", "business name",
    "name of my business", "what's my business name", "what is my business name",
    "call my business", "company name", "chosen in my earlier form", "i had choosed",
    "i had chosen", "what did i select", "what did i choose",
]

_PLATFORM_EXPLANATION = [
    "how does the audit work", "how does audit work", "what is this audit",
    "how it works", "how does this work", "benefits of this audit", "benefit of the audit",
    "what are the benefits", "why should i do this audit", "what is happening here",
    "what is going on here", "why am i here", "what do you do here",
]

_LIVE_DEMO_QUESTION = [
    "live demo", "what is this demo", "what's this demo", "demo chat", "demo window",
    "demo assistant",
]

_CONTACT_TRIGGERS = [
    "contact", "who do i contact", "who should i contact", "talk to a human",
    "talk to someone", "talk to a person", "speak to someone", "speak to a human",
    "reach you", "reach out", "get in touch", "email address", "your email",
    "phone number", "call you", "who runs this", "who owns this", "the owner",
    "customer support", "human support", "real person", "sales team",
]

# Owner/business contact email shown by the assistant when a visitor asks how
# to reach a human. Set OWNER_CONTACT_EMAIL in the environment to override.
OWNER_CONTACT_EMAIL = os.getenv("OWNER_CONTACT_EMAIL", "hello@yourbusiness.example")

_SOLUTION_EXPLANATION = [
    "how would it work", "how does it work", "explain the solution", "explain that solution",
    "tell me more about that", "how does that work", "understand this solution",
    "understand this", "help me understand", "explain this solution", "explain this",
    "help me get this", "help me with this solution", "walk me through", "more about this solution",
    "the solution has come",
]

_SOLUTION_DISCOVERY = [
    "what ai can help", "can ai automate", "what solution", "ai solution",
    "recommend an ai", "what kind of ai", "automate this", "help with this problem",
    "ai for my business", "what can ai do",
]

_EXAMPLE_TRIGGERS = [
    "give me an example", "give an example", "example for", "generate one",
    "show me an example", "can you give an example", "generate an example",
    "give for it",
]

_FIELD_HELP_GENERIC_WORDS = [
    "here", "write", "what to write", "should i enter", "fill in", "put here",
    "what do i do", "what do i put", "i don't understand", "i dont understand",
    "not sure how to answer", "now what", "what next", "what's next", "whats next",
    "now what to do", "what should i do", "what do i write", "what do i enter",
    "what do i type",
]

_TERM_TO_FIELD = {
    "bottleneck": "biggest_bottleneck",
    "repetitive task": "repetitive_tasks",
    "repetitive process": "repetitive_tasks",
    "team size": "team_size",
    "customer question": "common_customer_questions",
    "quick win": "quick_win",
    "high impact": "high_impact",
    "workflow automation": "workflow_automation",
    "human in the loop": "human_in_the_loop",
    "human-in-the-loop": "human_in_the_loop",
    "data availability": "data_availability",
}

_DEFINITION_RE = re.compile(
    r"what (?:is|are) (?:a |an |my )?(bottleneck|repetitive tasks?|team size|"
    r"quick win|high impact|workflow automation|human[- ]in[- ]the[- ]loop|"
    r"data availability|customer questions?)",
)


def _match_any(msg: str, phrases: List[str]) -> bool:
    return any(p in msg for p in phrases)


def _classify_general_topic(msg: str) -> str:
    """Canonical sub-classification for action=general.

    This is the SINGLE SOURCE OF TRUTH for what a "general" message is
    actually about. It is used both by the rule-based router and to
    RE-VALIDATE whatever topic the LLM router returns (see
    _classify_with_llm), because the LLM was previously allowed to invent
    arbitrary freeform topic strings (e.g. "off_topic", "chitchat") that
    didn't match any of the hardcoded cases in _compose_deterministic_reply.
    When that happened, every general-domain message -- including plain
    greetings -- silently fell through to the generic canned redirect,
    which is exactly the "irrational" looping behavior that was reported.
    Keeping topic classification in one deterministic place means the
    reply always matches the topic, regardless of which router produced it.
    """
    clean_msg = re.sub(r"[^\w\s]", "", msg)
    if clean_msg in _GREETINGS:
        return "greeting"
    if _match_any(msg, _CONTACT_TRIGGERS):
        return "contact"
    if _match_any(msg, _WHO_ARE_YOU):
        return "identity"
    if _match_any(msg, _GENERAL_TRIVIA):
        return "trivia"
    if _match_any(msg, _BUSINESS_IDENTITY):
        return "business_identity"
    if _match_any(msg, _LIVE_DEMO_QUESTION):
        return "live_demo"
    return "fallback"


def _extract_term(msg: str) -> Optional[str]:
    m = _DEFINITION_RE.search(msg)
    if m:
        return m.group(1)
    for term in _TERM_TO_FIELD:
        if term in msg:
            return term
    return None


# ==========================================================================
# 3. Router
# ==========================================================================

def classify_message(
    message: str,
    audit_context: Optional[Any] = None,
    session: Optional[_SessionMemory] = None,
) -> RouterDecision:
    if _llm_key_available():
        try:
            return _classify_with_llm(message, audit_context, session)
        except Exception as exc:
            print(f"[ROUTER LLM WARNING]: falling back to rule router ({exc})")
    return _classify_with_rules(message, audit_context)


def _classify_with_rules(message: str, audit_context: Optional[Any]) -> RouterDecision:
    msg = (message or "").strip().lower()
    clean_msg = re.sub(r"[^\w\s]", "", msg)

    current_field = getattr(audit_context, "current_field", None) if audit_context else None

    if clean_msg in _GREETINGS:
        return RouterDecision(domain="general", action=RouterAction.general, topic="greeting")

    if _match_any(msg, _CONTACT_TRIGGERS):
        return RouterDecision(domain="general", action=RouterAction.general, topic="contact")

    if _match_any(msg, _WHO_ARE_YOU):
        return RouterDecision(domain="general", action=RouterAction.general, topic="identity")

    if _match_any(msg, _GENERAL_TRIVIA):
        return RouterDecision(domain="general", action=RouterAction.general, topic="trivia")

    if _match_any(msg, _BUSINESS_IDENTITY):
        return RouterDecision(domain="general", action=RouterAction.general, topic="business_identity")

    if _match_any(msg, _LIVE_DEMO_QUESTION):
        return RouterDecision(domain="general", action=RouterAction.general, topic="live_demo")

    if _match_any(msg, _PLATFORM_EXPLANATION):
        return RouterDecision(domain="general", action=RouterAction.platform_explanation, topic="platform")

    term = _extract_term(msg)
    if term and ("what is" in msg or "what are" in msg or "what does" in msg or "explain" in msg):
        field_name = _TERM_TO_FIELD.get(term)
        return RouterDecision(
            domain="audit", action=RouterAction.definition, topic=field_name or term,
            needs_audit_rag=True, use_current_field=False,
        )

    if _match_any(msg, _EXAMPLE_TRIGGERS):
        return RouterDecision(
            domain="audit", action=RouterAction.example,
            topic=current_field, needs_audit_rag=True,
            use_current_field=bool(current_field), use_conversation_history=True,
        )

    if _match_any(msg, _SOLUTION_EXPLANATION):
        return RouterDecision(
            domain="solution", action=RouterAction.solution_explanation,
            needs_solution_rag=True, use_conversation_history=True,
        )

    if _match_any(msg, _SOLUTION_DISCOVERY):
        return RouterDecision(
            domain="solution", action=RouterAction.solution_discovery,
            needs_solution_rag=True, use_conversation_history=True,
        )

    if current_field and _match_any(msg, _FIELD_HELP_GENERIC_WORDS):
        return RouterDecision(
            domain="audit", action=RouterAction.field_help,
            topic=current_field, needs_audit_rag=True,
            use_current_field=True, use_conversation_history=True,
        )

    if term:
        field_name = _TERM_TO_FIELD.get(term)
        return RouterDecision(
            domain="audit", action=RouterAction.definition, topic=field_name or term,
            needs_audit_rag=True,
        )

    return RouterDecision(domain="general", action=RouterAction.general, topic="fallback")


def _classify_with_llm(
    message: str, audit_context: Optional[Any], session: Optional[_SessionMemory]
) -> RouterDecision:
    from pydantic import BaseModel as _PydModel
    from langchain_core.prompts import ChatPromptTemplate
    from app.engine.audit import _get_chat_model

    class _RouterOutput(_PydModel):
        domain: str
        action: str
        topic: Optional[str] = None
        needs_audit_rag: bool = False
        needs_solution_rag: bool = False
        use_current_field: bool = False
        use_conversation_history: bool = False

    llm = _get_chat_model()
    structured_llm = llm.with_structured_output(_RouterOutput)

    current_field = getattr(audit_context, "current_field", None) if audit_context else "None"
    current_question = getattr(audit_context, "current_question", None) if audit_context else "None"
    history_text = _recent_history_text(session) if session else "None"

    system = (
        "You are the intent router for an AI Business Audit copilot. Classify the visitor's "
        "message into exactly one action: platform_explanation, field_help, definition, example, "
        "solution_discovery, solution_explanation, navigation, or general.\n\n"
        "CRITICAL RULE: if a current form field is open, a vague message like 'what do I do here?' "
        "or 'I don't understand' almost always means field_help for THAT field -- prioritize the "
        "current form context over guessing from the words alone.\n"
        "Use solution_discovery only when the visitor is asking what AI could help their business. "
        "Use solution_explanation only for a follow-up like 'how would it work?' about a solution "
        "already discussed. Use definition for 'what is X' about audit vocabulary. Use general for "
        "greetings, off-topic trivia, asking who you are / what their selected business is, or "
        "asking how to contact/reach a human, the owner, or sales.\n\n"
        f"Current form field: {current_field}\n"
        f"Current form question: {current_question}\n"
        f"Recent conversation:\n{history_text}"
    )

    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "{input}")])
    chain = prompt | structured_llm
    result: _RouterOutput = chain.invoke({"input": message})

    try:
        action = RouterAction(result.action)
    except ValueError:
        action = RouterAction.general

    # The LLM router is free to return any string for `topic`, but the
    # deterministic composer only recognizes a fixed set of canonical topic
    # values for action=general (greeting/contact/identity/trivia/
    # business_identity/live_demo/fallback). If the LLM's freeform topic
    # didn't land on one of those exact strings, every such message used to
    # silently fall through to the generic canned redirect -- even plain
    # greetings. Re-classify deterministically so the reply always matches
    # what the visitor actually asked, regardless of what the LLM named it.
    topic = result.topic
    if action == RouterAction.general:
        topic = _classify_general_topic((message or "").strip().lower())

    return RouterDecision(
        domain=result.domain or "general",
        action=action,
        topic=topic,
        needs_audit_rag=result.needs_audit_rag,
        needs_solution_rag=result.needs_solution_rag,
        use_current_field=result.use_current_field,
        use_conversation_history=result.use_conversation_history,
    )


def route_user_message(message: str, audit_context: Optional[Any] = None) -> RouterBranch:
    return classify_message(message, audit_context).branch


# ==========================================================================
# 4. Retrieval
# ==========================================================================

def _format_guidance_chunk(obj: Dict[str, Any]) -> str:
    return (
        f"Field: {obj.get('field')}\n"
        f"Question: {obj.get('question')}\n"
        f"Definition: {obj.get('definition')}\n"
        f"Examples: {', '.join(obj.get('examples', []))}\n"
        f"Why We Ask: {obj.get('why_we_ask')}\n"
        f"Good Answer Example: {obj.get('good_answer_example', '')}"
    )


def retrieve_audit_guidance(
    decision: RouterDecision, message: str, audit_context: Optional[Any]
) -> Tuple[str, List[Dict[str, Any]]]:
    retriever = get_audit_guidance_retriever()
    current_field = getattr(audit_context, "current_field", None) if audit_context else None
    current_question = getattr(audit_context, "current_question", None) if audit_context else None

    lookup_field = decision.topic if (decision.topic in _TERM_TO_FIELD.values()) else None
    if decision.use_current_field and current_field:
        lookup_field = current_field
    elif decision.action == RouterAction.definition and decision.topic:
        lookup_field = decision.topic

    if lookup_field:
        obj = retriever.get_by_field(lookup_field)
        if obj:
            return _format_guidance_chunk(obj), [{"raw_object": obj, "item_id": obj.get("id"), "score": 1.0}]

    query = message
    if current_question:
        query = f"{message} {current_question}"
    hits = retriever.retrieve(query=query, top_k=2, min_score=0.12)
    if not hits:
        return "", []
    chunks = [_format_guidance_chunk(h["raw_object"]) for h in hits]
    return "\n\n".join(chunks), hits


def _format_solution_chunk(obj: Dict[str, Any]) -> str:
    return (
        f"Solution: {obj.get('solution_name')}\n"
        f"Category: {obj.get('category')}\n"
        f"Problems Solved: {', '.join(obj.get('problem', []))}\n"
        f"How It Works: {' '.join(obj.get('how_it_works', []))}\n"
        f"Benefits: {', '.join(obj.get('expected_benefits', []))}\n"
        f"Required Data: {', '.join(obj.get('required_data', []))}"
    )


def _build_audit_request_from_context(industry: Industry, audit_context: Optional[Any]) -> AuditRequest:
    answers = getattr(audit_context, "answers", None) or {} if audit_context else {}
    if isinstance(audit_context, dict):
        answers = audit_context.get("answers", {})

    team_size = answers.get("team_size") or 1
    try:
        team_size = int(team_size)
    except (TypeError, ValueError):
        team_size = 1
    team_size = max(1, team_size)

    rep_tasks = answers.get("repetitive_tasks") or []
    common_q = answers.get("common_customer_questions") or []
    if isinstance(rep_tasks, str):
        rep_tasks = [rep_tasks]
    if isinstance(common_q, str):
        common_q = [common_q]

    return AuditRequest(
        business_name=answers.get("business_name"),
        industry=industry,
        team_size=team_size,
        repetitive_tasks=rep_tasks,
        common_customer_questions=common_q,
        biggest_bottleneck=answers.get("biggest_bottleneck"),
        city=answers.get("city"),
    )


def retrieve_and_rank_solutions(
    message: str, industry: Industry, audit_context: Optional[Any]
) -> Tuple[str, List[Dict[str, Any]], List[Any]]:
    from app.engine.ranking_engine import rank_candidates

    answers = getattr(audit_context, "answers", None) or {} if audit_context else {}
    if isinstance(audit_context, dict):
        answers = audit_context.get("answers", {})

    problem_bits = []
    for key in ("repetitive_tasks", "common_customer_questions", "biggest_bottleneck"):
        val = answers.get(key)
        if isinstance(val, list):
            problem_bits.extend(val)
        elif val:
            problem_bits.append(str(val))
    query = " ".join(problem_bits + [message]).strip() or message

    ind_str = industry.value if hasattr(industry, "value") else str(industry)
    retriever = get_ai_solution_retriever()
    hits = retriever.retrieve(query=query, top_k=4, industry=ind_str, min_score=0.05)
    if not hits:
        return "", [], []

    audit_request = _build_audit_request_from_context(industry, audit_context)
    ranked = rank_candidates(hits, audit_request)

    chunks = [_format_solution_chunk(h["raw_object"]) for h in hits[:2]]
    return "\n\n".join(chunks), hits, ranked


# ==========================================================================
# 5. Industry example bank
# ==========================================================================

_INDUSTRY_EXAMPLES = {
    "biggest_bottleneck": {
        "cafe": "Peak-hour counter delays when staff manually handle WhatsApp orders while also serving in-person customers.",
        "restaurant": "Table reservation clashes during weekends due to manual phone booking logs.",
        "hospital": "Long patient check-in queues caused by manual registration data entry.",
        "hotel": "Slow guest responses during night shifts when reception staff is minimal.",
        "retail": "Daily manual stock reconciliation between store shelves and the POS system.",
        "hr": "Reimbursement approvals stalling because receipts are chased manually over email.",
        "real_estate": "Follow-ups on interested buyers slipping through because there's no automatic reminder system.",
        "education": "Admissions queries piling up over WhatsApp faster than staff can reply.",
    },
    "repetitive_tasks": {
        "cafe": "Answering repeated customer questions on WhatsApp about menu items, prices, opening hours, and table availability.",
        "restaurant": "Manually entering phone orders into the POS and updating table reservation slots.",
        "hospital": "Processing patient registration forms and verifying insurance coverage details manually.",
        "hotel": "Responding to guest emails about check-in policies, room amenities, and booking changes.",
        "retail": "Manual stock counts and invoice data entry into accounting spreadsheets.",
        "real_estate": "Sending manual listing follow-up emails and scheduling property site visits.",
        "hr": "Manually re-typing the same leave, WFH, and reimbursement policy answers to employees.",
        "education": "Answering the same admissions and fee-structure questions to every prospective parent.",
    },
    "common_customer_questions": {
        "cafe": "\"What are your opening hours?\", \"Do you have vegan options?\", \"Is a table free right now?\"",
        "restaurant": "\"Can I book a table for tonight?\", \"Is the curry spicy?\", \"Do you have a vegetarian menu?\"",
        "hospital": "\"What documents do I need to bring?\", \"Do you take my insurance?\", \"What are OPD hours?\"",
        "hotel": "\"What time is check-in?\", \"Is breakfast included?\", \"Do you have a pool?\"",
        "retail": "\"Is this item in stock?\", \"What's your return policy?\", \"Do you deliver?\"",
        "education": "\"What's the admission process?\", \"What are the fees?\", \"Is transport available?\"",
        "real_estate": "\"Is this property still available?\", \"What's the price per sq ft?\", \"Can I schedule a visit?\"",
        "hr": "\"How many leave days do I have left?\", \"When will my reimbursement be processed?\", \"What's the WFH policy?\"",
    },
    "team_size": {
        "cafe": "A small café is typically 3-8 people across baristas, counter staff, and kitchen; a busier one with multiple shifts might be 10-20.",
        "restaurant": "A single-location restaurant is often 8-25 people across kitchen, service, and management, depending on covers per night.",
        "hospital": "Even a small clinic usually has 15-40+ staff across doctors, nurses, front-desk, and admin.",
        "hotel": "A boutique hotel might run with 10-30 staff across front desk, housekeeping, and F&B; larger properties go well beyond that.",
        "retail": "A single store is often 3-15 staff; multi-outlet retailers add up quickly across locations.",
        "real_estate": "Many real estate teams are small ΓÇö 2-10 agents and support staff ΓÇö but some brokerages run 20+.",
        "hr": "Enter the size of the HR team itself, or the company-wide headcount if that's who the audit is for.",
        "education": "A single school or college campus commonly has 20-100+ staff across teaching and administration.",
    },
}


def _generate_industry_example(industry: str, field: Optional[str]) -> Optional[str]:
    if not field or field not in _INDUSTRY_EXAMPLES:
        return None
    bank = _INDUSTRY_EXAMPLES[field]
    ind = (industry or "").lower()
    return bank.get(ind)


# ==========================================================================
# 6. General-knowledge bank
# ==========================================================================

_TRIVIA_ANSWERS = {
    "president of india": "Droupadi Murmu is the President of India.",
    "capital of india": "New Delhi is the capital of India.",
}

_GENERAL_REDIRECTS = [
    "That's outside what I can help with directly, but I'm glad to get back to your audit whenever you're ready.",
    "I'll leave that one to a general search engine -- my focus is helping you finish this audit and find real AI opportunities for your business.",
    "Good question, just not one I can answer here. Let's get back to the audit whenever you're ready.",
]


def _pick_redirect(session: _SessionMemory) -> str:
    idx = len([h for h in session.history if h["role"] == "assistant"]) % len(_GENERAL_REDIRECTS)
    return _GENERAL_REDIRECTS[idx]


# ==========================================================================
# 7. Final response composer
# ==========================================================================

def _llm_key_available() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


async def _generate_with_llm(
    payload: ChatRequest,
    decision: RouterDecision,
    audit_rag_context: str,
    solution_rag_context: str,
    session: _SessionMemory,
) -> str:
    from langchain_core.prompts import ChatPromptTemplate
    from app.engine.audit import _get_chat_model

    llm = _get_chat_model()
    ctx = payload.audit_context
    ind = payload.industry.value if hasattr(payload.industry, "value") else str(payload.industry)
    c_field = getattr(ctx, "current_field", None) if ctx else None
    c_question = getattr(ctx, "current_question", None) if ctx else None
    audit_status = getattr(ctx, "audit_status", None) if ctx else None

    answers_str = "None"
    business_name = getattr(payload, "business_name", None) or "Your Business"
    
    if isinstance(ctx, dict):
        answers_str = str(ctx.get("answers", "None"))
        business_name = ctx.get("answers", {}).get("business_name") or business_name
        c_field = ctx.get("current_field", c_field)
        c_question = ctx.get("current_question", c_question)
        audit_status = ctx.get("audit_status", audit_status)
    elif ctx:
        answers_str = str(getattr(ctx, "answers", None) or "None")

    history_text = _recent_history_text(session)

    # ESCAPE CURLY BRACES SO LANGCHAIN DOES NOT TREAT THEM AS PROMPT VARIABLES
    safe_audit_rag = (audit_rag_context or "None").replace("{", "{{").replace("}", "}}")
    safe_solution_rag = (solution_rag_context or "None").replace("{", "{{").replace("}", "}}")
    safe_answers = answers_str.replace("{", "{{").replace("}", "}}")

    system_instruction = (
        f"You are the AI Audit Assistant for {business_name}. You behave like a "
        "helpful consultant sitting next to the visitor -- concise, conversational, plain English, "
        "never robotic, never repetitive. Never expose routing or retrieval details.\n\n"
        f"Selected industry: {ind}\n"
        f"Current form field: {c_field or 'None'}\n"
        f"Current form question: {c_question or 'None'}\n"
        f"Audit status: {audit_status or 'in_progress'}\n"
        f"Visitor's audit answers so far: {safe_answers}\n"
        f"Router decision: action={decision.action.value}, topic={decision.topic}\n"
        f"Recent conversation:\n{history_text}\n\n"
        f"Retrieved audit guidance:\n{safe_audit_rag}\n\n"
        f"Retrieved AI solution knowledge:\n{safe_solution_rag}\n\n"
        "Guidelines:\n"
        "1. Give direct, conversational answers tailored to the user's current step.\n"
        "2. Keep responses brief (2-4 sentences max).\n"
        "3. Never invent facts not present in the user's form context.\n"
        "4. If 'Retrieved AI solution knowledge' above contains the visitor's own "
        "completed audit (it will list their actual named solutions), you MUST only "
        "reference those exact solutions -- never introduce a different solution name "
        "or category from general knowledge, even if it seems plausible for their "
        "industry. If unsure whether something is in their audit, say you don't have "
        "that detail rather than guessing.\n"
        "5. If the visitor's audit is already complete (audit_status is 'completed'), "
        "do not explain how to fill out the wizard or what the audit tool is -- answer "
        "their question about their results, or if it's unrelated to the audit, briefly "
        "say so and offer to walk through one of their audit's findings instead."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("human", "{input}")
    ])
    chain = prompt | llm
    result = await chain.ainvoke({
        "input": payload.message,
    })
    return result.content


def _compose_deterministic_reply(
    payload: ChatRequest,
    decision: RouterDecision,
    audit_hits: List[Dict[str, Any]],
    solution_hits: List[Dict[str, Any]],
    ranked_solutions: List[Any],
    session: _SessionMemory,
) -> str:
    ctx = payload.audit_context
    ind = payload.industry.value if hasattr(payload.industry, "value") else str(payload.industry)
    current_field = getattr(ctx, "current_field", None) if ctx else None
    current_question = getattr(ctx, "current_question", None) if ctx else None
    
    answers = {}
    if isinstance(ctx, dict):
        answers = ctx.get("answers", {})
        current_field = ctx.get("current_field", current_field)
        current_question = ctx.get("current_question", current_question)
    elif ctx:
        answers = getattr(ctx, "answers", None) or {}

    msg_lower = payload.message.strip().lower()

    if decision.action == RouterAction.general:
        if decision.topic == "greeting":
            return (
                "Hi! 👋 If any question on this form is unclear, ask me here -- I'll explain it "
                "in plain language or give you an example for your business."
            )
        if decision.topic == "identity":
            return (
                "I'm your AI Audit Assistant 🤖 -- I explain form questions in plain language, "
                "give industry examples, and point out where AI could help once you've shared enough."
            )
        if decision.topic == "trivia":
            for key, answer in _TRIVIA_ANSWERS.items():
                if key in msg_lower:
                    return f"{answer}\n\nThat's outside my usual job though -- I'm here to help with your AI audit whenever you're ready to continue."
            return _pick_redirect(session)
        if decision.topic == "business_identity":
            asks_name = "name" in msg_lower and "industry" not in msg_lower and "business category" not in msg_lower
            if asks_name:
                if answers.get("business_name"):
                    return f"Your business name is **{answers['business_name']}**."
                return "You haven't entered a business name yet -- it's an optional field on this step, add it whenever you're ready."
            if ind and ind != "other":
                reply = f"You selected **{ind.capitalize()}** as your business industry."
                if answers.get("business_name"):
                    reply += f" Business name: **{answers['business_name']}**."
                if answers.get("team_size"):
                    reply += f" Team size: **{answers['team_size']} people**."
                return reply
            return (
                "I don't know your business industry yet because you haven't selected it. "
                "Once you choose it, I can tailor examples and recommendations to your business."
            )
        if decision.topic == "live_demo":
            return (
                "The **Live Demo** is a separate chat widget that shows what an actual AI assistant would look like "
                "for a business like yours -- it answers made-up customer questions (menu, pricing, hours, etc.) "
                "the way a real deployment might. It's independent from me: I'm here to help you fill out this audit."
            )
        if decision.topic == "contact":
            return (
                f"You can reach the team directly at **{OWNER_CONTACT_EMAIL}** -- or use the "
                "\"Want this built for real?\" form on this page to leave your details and we'll follow up personally."
            )
        return _pick_redirect(session)

    if decision.action == RouterAction.platform_explanation:
        return (
            "🎯 **What is the AI Business Audit?**\n"
            "It looks at your operations to find exact opportunities where AI can automate repetitive "
            "tasks, speed up customer responses, and reduce staff workload.\n\n"
            "**How it works:**\n"
            "1. Select your industry & team size\n"
            "2. Tell us your repetitive tasks, common customer questions, and biggest bottleneck\n"
            "3. Get an instant AI roadmap with Quick Wins, High Impact, and Workflow Automation ideas"
        )

    if decision.action in (RouterAction.field_help, RouterAction.definition, RouterAction.example):
        target_field = decision.topic or current_field
        industry_example = _generate_industry_example(ind, target_field)

        if audit_hits:
            obj = audit_hits[0]["raw_object"]
            question = obj.get("question") or current_question or "This question"
            definition = obj.get("definition", "")
            why = obj.get("why_we_ask", "")
            examples = obj.get("examples", [])

            parts = [f"**{question}**\n\n{definition}"]
            if decision.action == RouterAction.example and industry_example:
                parts.append(f"💡 **Example for a {ind.capitalize()}**: {industry_example}")
            elif examples:
                parts.append(f"💡 **Examples**: {', '.join(examples[:3])}")
            if decision.action != RouterAction.example and why:
                parts.append(f"🎯 **Why we ask**: {why}")
            return "\n\n".join(parts)

        if industry_example:
            return f"💡 **Example for a {ind.capitalize()}**: {industry_example}"
        if current_question:
            return f"In **{current_question}**, share real detail about your daily operations so we can calculate accurate AI time & cost savings."
        return "I can explain that -- tell me which question you're currently looking at, or select the field and ask again."

    if decision.action == RouterAction.solution_discovery:
        if ranked_solutions:
            top = ranked_solutions[0]
            session.last_solution_id = top.solution_id
            return (
                f"For your {ind.capitalize()}, a **{top.title}** ({top.category.value}) looks like a strong fit "
                f"({top.fit_label}).\n\n"
                f"✅ **Solves**: {top.problem_addressed}\n"
                f"✅ **How it works**: {top.how_it_works}\n"
                f"✅ **Estimated impact**: ~{top.estimated_hours_saved_weekly} hrs/week saved"
            )
        if solution_hits:
            obj = solution_hits[0]["raw_object"]
            session.last_solution_id = obj.get("solution_id")
            return (
                f"For your {ind.capitalize()}, a **{obj.get('solution_name')}** ({obj.get('category')}) "
                f"could help.\n\n✅ **How it works**: {' '.join(obj.get('how_it_works', []))}\n"
                f"✅ **Benefits**: {', '.join(obj.get('expected_benefits', []))}"
            )
        return (
            f"For a {ind.capitalize()}, a Customer Support & FAQ Assistant can typically handle a large share "
            "of repeat questions automatically once we know more about your specific bottleneck -- tell me a bit "
            "about what's slowing your team down most, and I'll narrow it down."
        )

    if decision.action == RouterAction.solution_explanation:
        obj = None
        if session.last_solution_id:
            obj = get_ai_solution_retriever().get_by_id(session.last_solution_id)
        if not obj and solution_hits:
            obj = solution_hits[0]["raw_object"]
        if obj:
            return (
                f"**How {obj.get('solution_name')} works:**\n\n"
                + "\n".join(f"{i+1}. {step}" for i, step in enumerate(obj.get("how_it_works", [])))
                + f"\n\n**Needs**: {', '.join(obj.get('required_data', []))}"
                + f"\n**Typical benefit**: {', '.join(obj.get('expected_benefits', [])[:1])}"
            )
        return (
            "I don't have a specific solution in view yet -- ask me 'what AI can help with this?' first, "
            "and then I can walk you through exactly how it would work."
        )

    return _pick_redirect(session)


def _suggested_replies(decision: RouterDecision, current_field: Optional[str]) -> List[str]:
    if decision.action in (RouterAction.field_help, RouterAction.definition, RouterAction.example):
        return ["Give me an example for my business", "What AI can help with this?"]
    if decision.action == RouterAction.solution_discovery:
        return ["How would it work?", "➡️ Continue Audit"]
    if decision.action == RouterAction.solution_explanation:
        return ["➡️ Continue Audit"]
    if decision.action == RouterAction.platform_explanation:
        return ["➡️ Continue Audit", "What do I do here?"]
    return []


# ==========================================================================
# 8. Orchestrator
# ==========================================================================

async def handle_audit_assistant_message(payload: ChatRequest) -> ChatResponse:
    session = _get_session(payload.session_id)

    try:
        message = (payload.message or "").strip()
        if not message:
            return ChatResponse(
                session_id=payload.session_id,
                reply="I didn't catch that -- what would you like to ask about the audit?",
                suggested_replies=[],
            )

        # ------------------------------------------------------------------
        # CHECK FOR DYNAMIC COMPLETED AUDIT DATA FIRST
        # ------------------------------------------------------------------
        ctx = payload.audit_context
        audit_result = None
        answers = {}

        if isinstance(ctx, dict):
            audit_result = ctx.get("audit_result")
            answers = ctx.get("answers", {})
        elif ctx:
            audit_result = getattr(ctx, "audit_result", None)
            answers = getattr(ctx, "answers", None) or {}

        business_name = answers.get("business_name") or getattr(payload, "business_name", None) or "Your Business"

        # Check session cache across clean and suffix-appended session IDs
        if not audit_result:
            clean_session_id = payload.session_id.replace("_audit_assistant", "")
            for candidate_key in (clean_session_id, payload.session_id):
                if candidate_key in SESSION_AUDIT_CACHE:
                    audit_result = SESSION_AUDIT_CACHE[candidate_key]
                    break

        # TEMP DIAGNOSTIC -- remove once audit_result is confirmed reaching this
        # branch reliably. Prints exactly what this request had available, so a
        # miss can be told apart instantly: (a) frontend never sent audit_result
        # at all -> "ctx_has_audit_result=False", from (b) session cache miss
        # -> check whether session_id/clean_session_id appear in cache_keys.
        print(
            f"[POST-AUDIT CHECK] session_id={payload.session_id!r} "
            f"ctx_present={ctx is not None} "
            f"ctx_has_audit_result={bool(getattr(ctx, 'audit_result', None) if ctx and not isinstance(ctx, dict) else (ctx or {}).get('audit_result') if isinstance(ctx, dict) else None)} "
            f"resolved_audit_result={bool(audit_result)} "
            f"cache_keys={list(SESSION_AUDIT_CACHE.keys())}"
        )

        # POST-AUDIT MODE: Return exact audit summary directly from cache
        if audit_result:
            formatted_report = format_audit_from_dict(audit_result, business_name)
            msg_lower = message.lower()

            # 1. Direct summary query -> Return exact generated report
            _summary_keywords = [
                "audit", "summar", "report", "opportunit", "solution",
                "recommend", "overview", "finding", "result", "explain my",
            ]
            if any(kw in msg_lower for kw in _summary_keywords):
                reply_text = formatted_report
            elif _match_any(msg_lower, _CONTACT_TRIGGERS):
                # 2. Contact query -> answer deterministically. This must never
                # be handed to the LLM: an LLM asked "who do I contact" with no
                # real contact info in its context will happily invent an
                # email address, which is worse than not answering at all.
                reply_text = (
                    f"You can reach the team directly at **{OWNER_CONTACT_EMAIL}** -- or use the "
                    "\"Want this built for real?\" form on this page to leave your details and "
                    "we'll follow up personally to walk through your audit results."
                )
            else:
                # 3. Contextual follow-up query
                if _llm_key_available():
                    try:
                        reply_text = await _generate_with_llm(
                            payload=payload,
                            decision=RouterDecision(domain="solution", action=RouterAction.solution_explanation),
                            audit_rag_context="",
                            solution_rag_context=formatted_report,
                            session=session
                        )
                    except Exception:
                        reply_text = formatted_report
                else:
                    reply_text = formatted_report

            _remember_turn(session, "user", message)
            _remember_turn(session, "assistant", reply_text)

            return ChatResponse(
                session_id=payload.session_id,
                reply=reply_text,
                suggested_replies=["How do we implement the quick wins?", "Tell me more about high impact solutions"]
            )

        # ------------------------------------------------------------------
        # PRE-AUDIT / FORM ASSISTANCE PIPELINE
        # ------------------------------------------------------------------
        decision = classify_message(message, payload.audit_context, session)
        print(
            f"[ROUTER]: action={decision.action.value} topic={decision.topic} "
            f"needs_audit_rag={decision.needs_audit_rag} needs_solution_rag={decision.needs_solution_rag} "
            f"via={'LLM' if _llm_key_available() else 'RULES'}"
        )

        audit_context_text, audit_hits = ("", [])
        solution_context_text, solution_hits, ranked = ("", [], [])

        if decision.needs_audit_rag:
            try:
                audit_context_text, audit_hits = retrieve_audit_guidance(decision, message, payload.audit_context)
            except Exception as exc:
                print(f"[AUDIT RAG ERROR]: {exc}")

        if decision.needs_solution_rag:
            try:
                solution_context_text, solution_hits, ranked = retrieve_and_rank_solutions(
                    message, payload.industry, payload.audit_context
                )
            except Exception as exc:
                print(f"[SOLUTION RAG ERROR]: {exc}")

        current_field = getattr(payload.audit_context, "current_field", None) if payload.audit_context else None
        if isinstance(payload.audit_context, dict):
            current_field = payload.audit_context.get("current_field", current_field)

        # Fixed-answer general topics (greeting / contact / identity / live_demo)
        # have one correct answer each and must NEVER be handed to the LLM.
        # Previously the LLM was tried first for every message whenever an API
        # key was configured, and the deterministic composer (which has the
        # correct canned answers, including the real contact email) was only
        # used if the LLM call raised an exception. That meant a successful
        # LLM call could freely hallucinate -- e.g. inventing vague "usual
        # contact channels" instead of the real email -- for a question that
        # has one exact right answer. These topics now always skip the LLM.
        _DETERMINISTIC_ONLY_TOPICS = {"greeting", "contact", "identity", "live_demo"}
        force_deterministic = (
            decision.action == RouterAction.general and decision.topic in _DETERMINISTIC_ONLY_TOPICS
        )

        reply: Optional[str] = None
        if _llm_key_available() and not force_deterministic:
            try:
                reply = await _generate_with_llm(
                    payload, decision, audit_context_text, solution_context_text, session
                )
                print("[GENERATION]: source=LLM")
                if decision.action == RouterAction.solution_discovery and ranked:
                    session.last_solution_id = ranked[0].solution_id
                elif decision.action == RouterAction.solution_discovery and solution_hits:
                    session.last_solution_id = solution_hits[0]["raw_object"].get("solution_id")
            except Exception as exc:
                print(f"[ASSISTANT LLM WARNING]: falling back to deterministic composer ({exc})")
                traceback.print_exc()

        if reply is None:
            print("[GENERATION]: source=DETERMINISTIC")
            reply = _compose_deterministic_reply(
                payload, decision, audit_hits, solution_hits, ranked, session
            )

        session.last_field = current_field or session.last_field
        _remember_turn(session, "user", message)
        _remember_turn(session, "assistant", reply)

        return ChatResponse(
            session_id=payload.session_id,
            reply=reply,
            suggested_replies=_suggested_replies(decision, current_field),
        )

    except Exception as exc:
        print(f"[AUDIT ASSISTANT FATAL ERROR]: {exc}")
        traceback.print_exc()
        return ChatResponse(
            session_id=payload.session_id,
            reply="Sorry, I hit a snag answering that -- you can keep filling out the audit, and try asking me again in a moment.",
            suggested_replies=[],
        )


# --------------------------------------------------------------------------
# Legacy-compatible wrappers
# --------------------------------------------------------------------------

def retrieve_branch_context(
    branch: RouterBranch,
    message: str,
    industry: Industry,
    audit_context: Optional[Any] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    if branch == RouterBranch.AUDIT_HELP:
        decision = RouterDecision(
            domain="audit", action=RouterAction.field_help,
            topic=getattr(audit_context, "current_field", None) if audit_context else None,
            needs_audit_rag=True, use_current_field=True,
        )
        return retrieve_audit_guidance(decision, message, audit_context)
    if branch == RouterBranch.SOLUTION_DISCOVERY:
        text, hits, _ = retrieve_and_rank_solutions(message, industry, audit_context)
        return text, hits
    return "", []


def build_copilot_context(
    message: str,
    industry: str,
    audit_state: Optional[Dict[str, Any]] = None,
) -> str:
    chunks: List[str] = []

    guidance_hits = get_audit_guidance_retriever().retrieve(query=message, top_k=2, min_score=0.12)
    if guidance_hits:
        chunks.append("--- LAYER 1: AUDIT GUIDANCE KNOWLEDGE ---")
        chunks.extend(_format_guidance_chunk(h["raw_object"]) for h in guidance_hits)

    solution_hits = get_ai_solution_retriever().retrieve(query=message, top_k=2, industry=industry, min_score=0.12)
    if solution_hits:
        chunks.append("--- LAYER 2: AI SOLUTION CATALOG KNOWLEDGE ---")
        chunks.extend(_format_solution_chunk(h["raw_object"]) for h in solution_hits)

    if audit_state:
        chunks.append("--- LAYER 3: LIVE VISITOR AUDIT CONTEXT ---")
        chunks.append(
            f"Industry: {audit_state.get('industry', industry)}\n"
            f"Repetitive tasks: {audit_state.get('repetitive_tasks', 'Not provided')}\n"
            f"Customer questions: {audit_state.get('common_customer_questions', 'Not provided')}\n"
            f"Bottleneck: {audit_state.get('biggest_bottleneck', 'Not provided')}"
        )

    return "\n\n".join(chunks)


async def generate_final_copilot_response(
    payload: ChatRequest,
    branch: RouterBranch,
    rag_context: str,
    raw_hits: List[Dict[str, Any]],
) -> ChatResponse:
    return await handle_audit_assistant_message(payload)