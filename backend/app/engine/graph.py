from __future__ import annotations

"""
Engine B — Interactive Micro-Demo Agents, PLUS the independent AI Audit
Conversion Assistant.

Two agents live in this file. They are architecturally separate on purpose
(see AGENT SPEC section 14, "Independence") — they do not share a compiled
graph, a system prompt, a tool list, or a chat-model getter:

  1. The per-industry demo agents (`run_demo_turn` / `_get_graph_app`) —
     Powers the "Try the demo" widget on the audit-wizard results page.

  2. The AI Audit Conversion Assistant (`run_audit_assistant_turn` /
     `_get_audit_graph_app`) — rebuilt below as a proper tool-calling
     LangGraph agent (see app/tools/audit_assistant_tools.py), with its own
     Groq-correct chat model getter.

Like Engine A, both degrade gracefully: if no LLM key is configured, or the
LLM call fails for any reason, a lightweight rule-based responder keeps the
relevant widget fully interactive with zero setup.
"""

import os
import random
import traceback
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.message import add_messages

from app.schemas import ChatRequest, ChatResponse, Industry

# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------

_compiled_graphs: dict = {}


async def run_demo_turn(payload: ChatRequest) -> ChatResponse:
    if _llm_available():
        try:
            return await _run_with_langgraph(payload)
        except Exception as exc:
            print(f"[DEMO ENGINE LLM ERROR]: {exc}")
            traceback.print_exc()
    return _run_rule_based(payload)


async def run_audit_assistant_turn(payload: ChatRequest) -> ChatResponse:
    if _llm_available():
        try:
            return await _run_audit_with_langgraph(payload)
        except Exception as exc:
            print(f"[AUDIT ASSISTANT LLM ERROR]: {exc}")
            traceback.print_exc()
    return _run_audit_rule_based(payload)


def _llm_available() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


# Groq's model catalog changes over time; override via env var if a model
# gets deprecated without needing a redeploy of code, just the env var.
_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


# ==========================================================================
# 1. DEMO ENGINE (Engine B) — UNCHANGED, independent from the audit assistant
# ==========================================================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    industry: str


class AuditAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    industry: str


def _get_graph_app():
    """Compile once and reuse; MemorySaver persists per-thread (session_id)."""
    if "app" in _compiled_graphs:
        return _compiled_graphs["app"]

    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, StateGraph

    def respond_node(state: AgentState):
        llm = _get_chat_model()
        system = SystemMessage(content=_system_prompt_for(state["industry"]))
        history = [system] + list(state["messages"])
        ai_msg = llm.invoke(history)
        return {"messages": [ai_msg]}

    workflow = StateGraph(AgentState)
    workflow.add_node("respond", respond_node)
    workflow.set_entry_point("respond")
    workflow.add_edge("respond", END)

    app = workflow.compile(checkpointer=MemorySaver())
    _compiled_graphs["app"] = app
    return app


async def _run_with_langgraph(payload: ChatRequest) -> ChatResponse:
    app = _get_graph_app()
    config = {"configurable": {"thread_id": payload.session_id}}

    result = await app.ainvoke(
        {"messages": [HumanMessage(content=payload.message)], "industry": payload.industry.value},
        config=config,
    )
    last = result["messages"][-1]
    return ChatResponse(
        session_id=payload.session_id,
        reply=last.content,
        suggested_replies=_suggested_replies(payload.industry),
    )


def _get_chat_model():
    """Demo engine's chat model."""
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=_GROQ_MODEL,
            api_key=groq_key,
            temperature=0.6,
        )
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=openai_key,
            temperature=0.6,
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.6,
    )


def _system_prompt_for(industry: str) -> str:
    base = _RULE_PROFILES.get(Industry(industry), _RULE_PROFILES[Industry.other])
    return (
        f"You are an AI business consultant and lead qualification assistant for a {industry} business. "
        f"Your job is to help the visitor explain their real business problem, recommend a concrete AI solution, "
        f"and qualify them for a next step. Persona: {base['persona']}. "
        "If the visitor asks about services, explain how custom AI systems automate repetitive work, assist employees, "
        "analyze business data, or improve customer and internal workflows. "
        "If they describe a problem, ask one clarifying question about frequency, current process, data, or software. "
        "When recommending a solution, use short bullet-style items and explain what it does for the business. "
        "Never say you will replace staff — say you assist them. Keep replies concise and end with a natural follow-up question."
    )


def _suggested_replies(industry: Industry) -> list:
    return _RULE_PROFILES.get(industry, _RULE_PROFILES[Industry.other])["suggestions"]


# ==========================================================================
# 2. AI AUDIT CONVERSION ASSISTANT — independent agent + its own tools
# ==========================================================================

def _get_audit_chat_model():
    """The audit assistant's OWN chat model getter."""
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=_GROQ_MODEL,
            api_key=groq_key,
            temperature=0.4,
        )
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=openai_key,
            temperature=0.4,
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.4,
    )


def _get_audit_tools():
    """Safely fetch audit tools or return empty list if tool file doesn't exist yet."""
    try:
        from app.tools.audit_assistant_tools import ALL_AUDIT_ASSISTANT_TOOLS
        return ALL_AUDIT_ASSISTANT_TOOLS
    except Exception as e:
        print(f"[WARNING]: Could not import app.tools.audit_assistant_tools ({e}). Running without custom tools.")
        return []


def _get_audit_graph_app():
    """Compile a separate audit-assistant graph."""
    if "audit_app" in _compiled_graphs:
        return _compiled_graphs["audit_app"]

    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    audit_tools = _get_audit_tools()

    def respond_node(state: AuditAgentState):
        model = _get_audit_chat_model()
        if audit_tools:
            llm = model.bind_tools(audit_tools)
        else:
            llm = model

        system = SystemMessage(content=_audit_system_prompt(state["industry"]))
        history = [system] + list(state["messages"])
        ai_msg = llm.invoke(history)
        return {"messages": [ai_msg]}

    workflow = StateGraph(AuditAgentState)
    workflow.add_node("respond", respond_node)

    if audit_tools:
        tool_node = ToolNode(audit_tools)
        workflow.add_node("tools", tool_node)
        workflow.set_entry_point("respond")
        workflow.add_conditional_edges("respond", tools_condition, {"tools": "tools", END: END})
        workflow.add_edge("tools", "respond")
    else:
        workflow.set_entry_point("respond")
        workflow.add_edge("respond", END)

    app = workflow.compile(checkpointer=MemorySaver())
    _compiled_graphs["audit_app"] = app
    return app


async def _run_audit_with_langgraph(payload: ChatRequest) -> ChatResponse:
    app = _get_audit_graph_app()
    config = {"configurable": {"thread_id": payload.session_id}}

    result = await app.ainvoke(
        {"messages": [HumanMessage(content=payload.message)], "industry": payload.industry.value},
        config=config,
    )
    last = result["messages"][-1]
    return ChatResponse(
        session_id=payload.session_id,
        reply=last.content,
        suggested_replies=_audit_suggested_replies(payload.industry),
    )


def _audit_system_prompt(industry: str) -> str:
    base = _RULE_PROFILES.get(Industry(industry), _RULE_PROFILES[Industry.other])
    return (
        "You are an AI Audit Assistant embedded on a business website. Your primary purpose is to "
        "help website visitors understand and complete the company's AI Audit in a clear, friendly, "
        "and time-saving manner.\n\n"
        "Guidelines:\n"
        "1. Give direct, sharp, well-structured answers (use bullet points when explaining features or problems solved).\n"
        "2. Answer questions about what the audit solves, how it works, and definitions cleanly without repeating generic filler phrases.\n"
        "3. For greetings, respond politely and explain briefly how you can help.\n"
        "4. For off-topic questions (sports, trivia, general chat), respond politely with a short friendly note and bridge back to business AI automation.\n"
        "5. Keep responses concise, helpful, and natural.\n"
        f"Business context: Industry framing is {industry} ({base['persona']})."
    )


def _audit_suggested_replies(industry: Industry) -> list:
    return [
        "✨ Start AI Audit",
        "What problems does the audit solve?",
        "How does the audit work?",
    ]


def _run_audit_rule_based(payload: ChatRequest) -> ChatResponse:
    text = payload.message.strip().lower()

    if text in {"", "hi", "hello", "hey", "start", "hiii", "hii", "hi!"}:
        reply = (
            "Hi! 👋 I'm your AI Business Assistant. I can help you discover where AI can save your team time, reduce errors, and simplify repeat work. "
            "Ask me anything about the audit, or tell me one task your business repeats!"
        )
    elif any(phrase in text for phrase in ["problem", "solve", "why audit", "what problem", "what problems"]):
        reply = (
            "The AI Audit solves 3 core operational challenges:\n\n"
            "• ⏱️ **Time Waste**: Pinpoints manual repeat tasks (data entry, scheduling, status updates) taking up team hours.\n"
            "• ❌ **Human Error**: Identifies error-prone processes that can be standardized with AI.\n"
            "• 🎯 **Unclear Strategy**: Delivers a clear, prioritized AI roadmap with estimated time savings & before/after workflows!"
        )
    elif any(phrase in text for phrase in ["how does", "how it work", "how it works", "how do you help", "how you help", "what do you do", "help"]):
        reply = (
            "The free AI Audit works in 3 easy steps:\n\n"
            "1. Select your industry & team size.\n"
            "2. Describe your main manual process or bottleneck.\n"
            "3. Receive an instant AI Implementation Roadmap showing exact tool ideas and before/after workflows!"
        )
    elif any(phrase in text for phrase in ["cricket", "batsman", "weather", "movie", "sports", "game"]):
        reply = (
            "That's a great topic! While I specialize in business AI & workflow automation rather than general trivia, "
            "I'd love to help you find out where AI can save your business time and money. Ready to check out the free audit?"
        )
    elif any(phrase in text for phrase in ["start", "begin", "go ahead", "let's do it", "let me do it", "i want the audit", "yes", "sure"]):
        reply = (
            "Great! The AI Audit reviews your current operations and identifies the most practical opportunities for automation and improvement. "
            "Ready to start the free audit now?"
        )
    else:
        reply = (
            "Thanks for sharing! That sounds like an operational area where AI automation can bring high impact. "
            "Our free AI audit will analyze your process and map out custom recommendations. Shall we start?"
        )

    return ChatResponse(
        session_id=payload.session_id,
        reply=reply,
        suggested_replies=_audit_suggested_replies(payload.industry),
    )


# --------------------------------------------------------------------------
# Rule-based fallback (zero-setup, fully interactive without an API key)
# --------------------------------------------------------------------------

_RULE_PROFILES = {
    Industry.cafe: {
        "persona": "a friendly café assistant recommending drinks and food",
        "greeting": "Hi! I'm your café's AI assistant demo. Ask me what's good here, or tell me what you're in the mood for.",
        "keywords": {
            "sweet": "If you like something sweet, our Caramel Cold Brew or Belgian Waffle are top picks today.",
            "strong": "For a strong kick, go with our double-shot Espresso or Vietnamese Cold Coffee.",
            "coffee": "Our Vietnamese Cold Coffee is the house special — bold, slightly sweet, served over ice.",
            "vegan": "We've got a vegan Banana Oat Muffin and an Almond Milk Latte that pair really well.",
            "price": "Most of our drinks run ₹120–220, and food items are ₹150–350.",
            "hours": "We're open 8 AM to 10 PM every day, including weekends.",
        },
        "fallback": "Great question — in the real deployment, I'd check your live menu data to answer that precisely. For this demo, try asking about 'sweet', 'strong', 'vegan', 'price', or 'hours'.",
        "suggestions": ["What's something sweet?", "Any vegan options?", "What are your hours?"],
    },
    Industry.restaurant: {
        "persona": "a restaurant assistant helping with bookings and menu questions",
        "greeting": "Hello! I can help you book a table or answer menu questions. What would you like to know?",
        "keywords": {
            "book": "I can check availability — what time and how many guests?",
            "table": "Sure, let me know the date, time, and party size and I'll check availability.",
            "spicy": "Our Chef's Curry and Szechuan Noodles are the spiciest on the menu — order them mild if you're unsure!",
            "vegetarian": "We've got a full vegetarian section — the Paneer Tikka and Mushroom Risotto are favorites.",
            "price": "Mains range from ₹250–600 depending on the dish.",
            "hours": "We're open for lunch 12–3 PM and dinner 7–11 PM.",
        },
        "fallback": "In the live version, I'd pull this from your reservation system. For this demo, try 'book a table', 'spicy', 'vegetarian', 'price', or 'hours'.",
        "suggestions": ["Book a table for 4 tonight", "What's spicy on the menu?", "Vegetarian options?"],
    },
    Industry.hospital: {
        "persona": "a patient-facing assistant for appointments and general info, never giving medical advice",
        "greeting": "Hi, I'm the clinic's AI assistant demo. I can help with appointment timings and general information — for anything medical, I'll always connect you with staff.",
        "keywords": {
            "appointment": "I can help schedule that. Which department, and what day works for you?",
            "doctor": "Could you tell me the specialty you need? I'll show available doctors and slots.",
            "documents": "Please bring a valid photo ID and any previous prescriptions or reports.",
            "insurance": "We accept most major insurance providers — I can check a specific one if you name it.",
            "hours": "OPD hours are 9 AM–6 PM, Monday to Saturday. Emergency is 24/7.",
        },
        "fallback": "For anything medical, I'd always route you to clinical staff. For this demo, try 'appointment', 'documents', 'insurance', or 'hours'.",
        "suggestions": ["Book an appointment", "What documents do I need?", "OPD hours?"],
    },
    Industry.hotel: {
        "persona": "a hotel concierge assistant",
        "greeting": "Welcome! I'm your hotel's AI concierge demo. Ask me about check-in, amenities, or local recommendations.",
        "keywords": {
            "checkin": "Check-in is from 2 PM, and check-out is by 11 AM. Early check-in is subject to availability.",
            "check-in": "Check-in is from 2 PM, and check-out is by 11 AM. Early check-in is subject to availability.",
            "pool": "Our rooftop pool is open 6 AM–9 PM, towels provided at the pool desk.",
            "breakfast": "Breakfast is served 7–10:30 AM in the main restaurant, included with most room rates.",
            "wifi": "Wi-Fi is complimentary — the network name and password are on your room key sleeve.",
            "local": "For local recommendations, the nearby heritage market and lakeside walk are guest favorites.",
        },
        "fallback": "In the live version, I'd pull this from your property system. For this demo, try 'check-in', 'pool', 'breakfast', 'wifi', or 'local'.",
        "suggestions": ["What time is check-in?", "Any local recommendations?", "Is breakfast included?"],
    },
    Industry.hr: {
        "persona": "an internal HR policy assistant for employees",
        "greeting": "Hi, I'm the internal HR assistant demo. Ask me about leave, reimbursement, or onboarding.",
        "keywords": {
            "leave": "Employees get 18 paid leave days a year, plus public holidays. Apply at least 2 days in advance where possible.",
            "reimbursement": "Submit reimbursements with receipts within 30 days; approvals typically take 3–5 business days.",
            "onboarding": "New hires get a 3-day onboarding covering policies, tools, and team introductions.",
            "wfh": "Hybrid policy allows up to 2 work-from-home days per week, manager-approved.",
            "policy": "I can pull the exact clause from the handbook — which policy are you asking about?",
        },
        "fallback": "In the live version, I'd search your actual HR handbook. For this demo, try 'leave', 'reimbursement', 'onboarding', or 'wfh'.",
        "suggestions": ["How many leave days do I get?", "How does reimbursement work?", "What's the WFH policy?"],
    },
    Industry.retail: {
        "persona": "a retail shop assistant helping with products and stock",
        "greeting": "Hi! I'm your shop's AI assistant demo. Ask about products, stock, or prices.",
        "keywords": {
            "stock": "Let me know the product name and I'll check live stock for you.",
            "price": "Prices vary by product — tell me which item and I'll quote it.",
            "size": "We usually carry S–XXL; I can check a specific size on request.",
            "return": "Returns are accepted within 7 days with the receipt, unused and tagged.",
            "delivery": "We offer same-city delivery within 24–48 hours.",
        },
        "fallback": "In the live version, I'd check your live inventory system. For this demo, try 'stock', 'price', 'size', 'return', or 'delivery'.",
        "suggestions": ["Is this in stock?", "What's your return policy?", "Do you deliver?"],
    },
    Industry.real_estate: {
        "persona": "a real estate assistant qualifying leads and answering listing questions",
        "greeting": "Hi! I'm the AI assistant demo for this listing. Ask me about price, availability, or booking a visit.",
        "keywords": {
            "price": "This listing is priced at ₹85 lakh, negotiable for a quick close — want the full breakdown?",
            "visit": "I can book a site visit — what day and time works for you?",
            "available": "Yes, this unit is currently available. Would you like to schedule a visit?",
            "amenities": "This property includes covered parking, 24/7 security, and a clubhouse.",
            "loan": "We work with partner banks who can pre-approve a home loan within 48 hours.",
        },
        "fallback": "In the live version, I'd pull this from your live listings database. For this demo, try 'price', 'visit', 'available', or 'amenities'.",
        "suggestions": ["What's the price?", "Book a site visit", "What amenities are included?"],
    },
    Industry.education: {
        "persona": "an assistant for a school or coaching center helping with admissions and doubts",
        "greeting": "Hi! I'm the AI assistant demo for this institute. Ask about admissions, fees, or a subject doubt.",
        "keywords": {
            "admission": "Admissions are open — I can note your details and connect you with our counselor.",
            "fee": "Fees vary by program; tell me which course and I'll share the exact structure.",
            "schedule": "Classes run Monday–Saturday; I can share the exact timetable for your grade or course.",
            "doubt": "Go ahead and ask your question — I'll do my best, and flag anything tricky to your teacher.",
        },
        "fallback": "In the live version, I'd pull this from your actual admissions and curriculum data. For this demo, try 'admission', 'fee', 'schedule', or ask a doubt.",
        "suggestions": ["How do I apply?", "What's the fee structure?", "I have a doubt about a topic"],
    },
    Industry.other: {
        "persona": "a general-purpose customer assistant for a small business",
        "greeting": "Hi! I'm a demo AI assistant. Ask me anything a customer might ask your business.",
        "keywords": {
            "hours": "In the live version, I'd answer from your real business hours.",
            "price": "In the live version, I'd answer from your real pricing.",
        },
        "fallback": "In a real deployment, I'd answer from your business's own data. Try asking about hours, pricing, or a common question your customers ask.",
        "suggestions": ["What are your hours?", "What do you offer?", "How do I contact you?"],
    },
}


def _run_rule_based(payload: ChatRequest) -> ChatResponse:
    profile = _RULE_PROFILES.get(payload.industry, _RULE_PROFILES[Industry.other])
    text = payload.message.strip().lower()

    if text in {"", "hi", "hello", "hey", "start"}:
        reply = profile["greeting"]
    else:
        reply = None
        for keyword, answer in profile["keywords"].items():
            if keyword in text:
                reply = answer
                break
        if reply is None:
            reply = profile["fallback"]

    return ChatResponse(
        session_id=payload.session_id,
        reply=reply,
        suggested_replies=random.sample(
            profile["suggestions"], k=min(3, len(profile["suggestions"]))
        ),
    )