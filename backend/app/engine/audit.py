"""
Engine A — Fast AI Audit Generator.

Design goal: respond in well under 2 seconds, always return a schema-valid
AuditResponse, and never hard-fail the demo just because no LLM API key is
configured. Strategy:

  1. If `GROQ_API_KEY` is present, use LangChain's `with_structured_output`
     against AuditResponse for a real, personalized single-pass generation.
  2. If no key is configured, or the LLM call raises/times out, fall back to
     a deterministic, industry-aware rule engine (`_build_fallback_audit`)
     so the product works out of the box in a demo/sales-call setting.
"""

from __future__ import annotations

import os
from typing import List

from app.schemas import (
    AISolution,
    AuditRequest,
    AuditResponse,
    BeforeAfter,
    Industry,
    SolutionCategory,
)

LLM_TIMEOUT_SECONDS = 8


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

async def generate_business_audit(payload: AuditRequest) -> AuditResponse:
    if _llm_available():
        try:
            return await _generate_with_llm(payload)
        except Exception:
            # Never let a flaky LLM call break the sales demo.
            pass
    return _build_fallback_audit(payload)


def _llm_available() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


# --------------------------------------------------------------------------
# LLM path (LangChain + Pydantic structured output)
# --------------------------------------------------------------------------

async def _generate_with_llm(payload: AuditRequest) -> AuditResponse:
    from langchain_core.prompts import ChatPromptTemplate

    llm = _get_chat_model()
    structured_llm = llm.with_structured_output(AuditResponse)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an AI solutions consultant. Given a small/medium "
                "business's profile, produce a realistic, non-hyped audit: "
                "one Quick Win, one High Impact, and one Workflow Automation "
                "solution. Be concrete and specific to the industry and the "
                "tasks/questions provided. Estimate hours and INR saved per "
                "week conservatively. Keep language plain, no jargon. "
                "Also produce a 3-4 step 'before' workflow (human-only) and "
                "a 3-4 step 'after' workflow (AI-assisted, human-confirmed) "
                "for the before_after field. Set recommended_demo to the "
                "industry key that best matches: cafe, restaurant, hospital, "
                "hotel, hr, retail, real_estate, education, or other.",
            ),
            (
                "human",
                "Industry: {industry}\n"
                "Business name: {business_name}\n"
                "Team size: {team_size}\n"
                "Repetitive tasks: {tasks}\n"
                "Common customer questions: {questions}\n"
                "Biggest bottleneck: {bottleneck}\n"
                "City: {city}",
            ),
        ]
    )

    chain = prompt | structured_llm
    result = await chain.ainvoke(
        {
            "industry": payload.industry.value,
            "business_name": payload.business_name or "Not provided",
            "team_size": payload.team_size,
            "tasks": ", ".join(payload.repetitive_tasks) or "Not provided",
            "questions": ", ".join(payload.common_customer_questions) or "Not provided",
            "bottleneck": payload.biggest_bottleneck or "Not provided",
            "city": payload.city or "Not provided",
        }
    )
    return result


def _get_chat_model():
    """Returns Groq or fallback model instance based on available environment variables."""
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=groq_key,
            temperature=0.4,
            timeout=LLM_TIMEOUT_SECONDS,
        )
    elif os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.4,
            timeout=LLM_TIMEOUT_SECONDS,
        )
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.4,
            timeout=LLM_TIMEOUT_SECONDS,
        )


# --------------------------------------------------------------------------
# Deterministic fallback (no API key required — works instantly, offline)
# --------------------------------------------------------------------------

_INDUSTRY_LIBRARY = {
    Industry.cafe: {
        "summary": "Cafés lose staff time to repeating the same menu, allergen "
        "and recommendation answers. A WhatsApp-based AI assistant can absorb "
        "that load and even lift average order value.",
        "solutions": [
            AISolution(
                title="WhatsApp Menu & FAQ Assistant",
                category=SolutionCategory.quick_win,
                problem_addressed="Staff repeatedly answer the same questions about menu, ingredients and hours.",
                how_it_works="A WhatsApp-connected assistant answers instantly from your menu and FAQ data, and hands off to a human for anything unusual.",
                estimated_hours_saved_weekly=6,
                estimated_cost_saved_weekly_inr=3000,
            ),
            AISolution(
                title="AI Recommendation Engine",
                category=SolutionCategory.high_impact,
                problem_addressed="New or hesitant customers don't know what to order and default to the cheapest, most familiar item.",
                how_it_works="Understands stated preferences (sweet, strong, dairy-free) and suggests specific menu items, the way a good waiter would.",
                estimated_hours_saved_weekly=3,
                estimated_cost_saved_weekly_inr=8000,
            ),
            AISolution(
                title="Feedback & Review Digest",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Owner has no time to read every review or feedback form and misses recurring complaints.",
                how_it_works="Collects feedback from WhatsApp, Google and in-store forms, and emails a weekly digest of themes and urgent issues.",
                estimated_hours_saved_weekly=2,
                estimated_cost_saved_weekly_inr=1500,
            ),
        ],
        "before": [
            "Customer asks a staff member what to order",
            "Staff member recalls menu details from memory",
            "Staff member recommends based on guesswork or habit",
            "Feedback, if any, is never logged",
        ],
        "after": [
            "Customer asks the AI assistant on WhatsApp or a table QR code",
            "Assistant checks the live menu and stated preferences",
            "Assistant recommends specific items with reasons",
            "Staff confirms and personalizes; feedback is logged automatically",
        ],
    },
    Industry.restaurant: {
        "summary": "Restaurants juggle reservations, repeat menu questions and "
        "inconsistent service quality across shifts. AI can standardize the "
        "first response while staff focus on the table.",
        "solutions": [
            AISolution(
                title="Reservation & FAQ Bot",
                category=SolutionCategory.quick_win,
                problem_addressed="Phone lines are busy during peak hours, causing missed bookings.",
                how_it_works="Handles bookings, timing and menu questions over WhatsApp, syncing to your existing reservation sheet or system.",
                estimated_hours_saved_weekly=8,
                estimated_cost_saved_weekly_inr=4000,
            ),
            AISolution(
                title="Dish & Pairing Recommender",
                category=SolutionCategory.high_impact,
                problem_addressed="Guests unfamiliar with the menu under-order or ask overworked staff for guidance.",
                how_it_works="Digital assistant suggests dishes and pairings based on taste, spice tolerance and dietary needs.",
                estimated_hours_saved_weekly=3,
                estimated_cost_saved_weekly_inr=6000,
            ),
            AISolution(
                title="Shift Report Automation",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Manager spends late nights compiling sales and waste reports by hand.",
                how_it_works="Pulls POS and inventory data automatically into a daily summary sent to the manager.",
                estimated_hours_saved_weekly=4,
                estimated_cost_saved_weekly_inr=2000,
            ),
        ],
        "before": [
            "Guest calls during peak hours and often can't get through",
            "Staff manually check a paper or spreadsheet booking log",
            "Menu questions answered inconsistently across shifts",
            "Manager compiles reports manually at night",
        ],
        "after": [
            "Guest books and asks questions on WhatsApp anytime",
            "Assistant checks live availability and confirms instantly",
            "Menu answers are consistent and accurate every time",
            "Manager receives an automatic daily report",
        ],
    },
    Industry.hospital: {
        "summary": "Hospitals and clinics field a high volume of repetitive "
        "patient questions and paperwork. An AI assistant reduces front-desk "
        "load while keeping every clinical decision with staff.",
        "solutions": [
            AISolution(
                title="Patient FAQ & Appointment Assistant",
                category=SolutionCategory.quick_win,
                problem_addressed="Reception fields the same questions about timings, doctors and documents needed.",
                how_it_works="WhatsApp assistant answers common questions and books/reschedules appointments, escalating anything medical to staff.",
                estimated_hours_saved_weekly=10,
                estimated_cost_saved_weekly_inr=5000,
            ),
            AISolution(
                title="Policy & SOP Knowledge Search",
                category=SolutionCategory.high_impact,
                problem_addressed="Staff waste time searching printed manuals for protocols and insurance policies.",
                how_it_works="A RAG-based search system lets staff ask questions in plain language and get the exact policy passage, with a source citation.",
                estimated_hours_saved_weekly=5,
                estimated_cost_saved_weekly_inr=4000,
            ),
            AISolution(
                title="Post-Visit Follow-up Routing",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Follow-up calls and reminders are inconsistent, hurting patient outcomes.",
                how_it_works="Automatically schedules and sends follow-up reminders, routing any concerning response to a nurse.",
                estimated_hours_saved_weekly=4,
                estimated_cost_saved_weekly_inr=2500,
            ),
        ],
        "before": [
            "Patient calls or visits reception with a routine question",
            "Staff pause clinical/admin work to answer",
            "Policy lookups happen by flipping through printed manuals",
            "Follow-ups are manual and often skipped",
        ],
        "after": [
            "Patient messages the AI assistant on WhatsApp",
            "Routine questions and bookings are handled instantly",
            "Staff search policies in plain language with cited answers",
            "Follow-ups are scheduled automatically; humans confirm care decisions",
        ],
    },
    Industry.hotel: {
        "summary": "Hotels get the same pre-stay and in-stay questions on "
        "repeat across every channel. AI assistants can answer instantly "
        "while staff focus on guests physically present.",
        "solutions": [
            AISolution(
                title="Pre-Stay & In-Stay Concierge Bot",
                category=SolutionCategory.quick_win,
                problem_addressed="Front desk repeats answers about check-in, amenities and local recommendations.",
                how_it_works="WhatsApp concierge answers instantly, escalating special requests to staff.",
                estimated_hours_saved_weekly=9,
                estimated_cost_saved_weekly_inr=5000,
            ),
            AISolution(
                title="Room & Upsell Recommender",
                category=SolutionCategory.high_impact,
                problem_addressed="Upsell opportunities (room upgrades, spa, late checkout) are missed at the desk.",
                how_it_works="Suggests relevant upgrades based on guest profile and stay purpose at the right moment.",
                estimated_hours_saved_weekly=2,
                estimated_cost_saved_weekly_inr=9000,
            ),
            AISolution(
                title="Housekeeping & Maintenance Routing",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Requests logged on paper get delayed or lost between shifts.",
                how_it_works="Requests are captured and routed to the right team automatically, with status tracking.",
                estimated_hours_saved_weekly=5,
                estimated_cost_saved_weekly_inr=2500,
            ),
        ],
        "before": [
            "Guest calls the front desk with a routine question",
            "Staff interrupt current guest interactions to respond",
            "Upsell opportunities are inconsistently offered",
            "Housekeeping/maintenance requests are logged on paper",
        ],
        "after": [
            "Guest messages the AI concierge on WhatsApp",
            "Routine questions are answered instantly, 24/7",
            "Relevant upsells are offered automatically at the right moment",
            "Requests are routed and tracked digitally, staff confirm completion",
        ],
    },
    Industry.hr: {
        "summary": "HR teams answer the same policy questions dozens of "
        "times a month. An internal assistant frees them for higher-value "
        "people work.",
        "solutions": [
            AISolution(
                title="HR Policy Q&A Assistant",
                category=SolutionCategory.quick_win,
                problem_addressed="Employees repeatedly ask HR about leave, reimbursement and policy details.",
                how_it_works="An internal chat assistant answers from your HR handbook, escalating edge cases to HR staff.",
                estimated_hours_saved_weekly=7,
                estimated_cost_saved_weekly_inr=3500,
            ),
            AISolution(
                title="Onboarding Assistant",
                category=SolutionCategory.high_impact,
                problem_addressed="New hires need repeated hand-holding through the same onboarding steps.",
                how_it_works="Guides new employees through documentation, training and checklist items automatically.",
                estimated_hours_saved_weekly=4,
                estimated_cost_saved_weekly_inr=2000,
            ),
            AISolution(
                title="Leave & Reimbursement Routing",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Approvals are tracked manually across email and spreadsheets.",
                how_it_works="Requests are captured, routed to the right approver, and tracked automatically.",
                estimated_hours_saved_weekly=5,
                estimated_cost_saved_weekly_inr=2000,
            ),
        ],
        "before": [
            "Employee emails or walks up to HR with a policy question",
            "HR staff pause other work to answer",
            "New hires are manually walked through onboarding steps",
            "Leave/reimbursement approvals tracked in spreadsheets",
        ],
        "after": [
            "Employee asks the internal AI assistant directly",
            "Routine policy questions are answered instantly and consistently",
            "New hires are guided through onboarding automatically",
            "Approvals route automatically; HR confirms exceptions only",
        ],
    },
    Industry.retail: {
        "summary": "Retail shops repeat the same product and stock questions "
        "constantly. AI can qualify and guide customers before a staff "
        "member ever needs to step in.",
        "solutions": [
            AISolution(
                title="WhatsApp Product Assistant",
                category=SolutionCategory.quick_win,
                problem_addressed="Staff spend time answering repetitive product availability and pricing questions.",
                how_it_works="Assistant answers from your live product catalog and hands off complex queries to staff.",
                estimated_hours_saved_weekly=6,
                estimated_cost_saved_weekly_inr=3000,
            ),
            AISolution(
                title="Personalized Recommendation Engine",
                category=SolutionCategory.high_impact,
                problem_addressed="Customers browsing don't get guidance and often leave without buying.",
                how_it_works="Recommends products based on stated needs, past purchases, or browsing behavior.",
                estimated_hours_saved_weekly=2,
                estimated_cost_saved_weekly_inr=10000,
            ),
            AISolution(
                title="Inventory Reorder Alerts",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Stockouts happen because reorder points are tracked manually or not at all.",
                how_it_works="Monitors stock levels and automatically flags what needs reordering, when.",
                estimated_hours_saved_weekly=3,
                estimated_cost_saved_weekly_inr=1500,
            ),
        ],
        "before": [
            "Customer asks staff if an item is in stock or its price",
            "Staff checks manually, sometimes incorrectly",
            "Browsing customers get little personalized guidance",
            "Reorders happen only when someone notices a stockout",
        ],
        "after": [
            "Customer asks the AI assistant on WhatsApp or in-store kiosk",
            "Assistant checks live inventory and answers instantly",
            "Assistant recommends related or better-fit products",
            "Reorder alerts are generated automatically before stockouts",
        ],
    },
    Industry.real_estate: {
        "summary": "Real estate teams lose leads to slow response times on "
        "repetitive listing questions. AI can qualify and respond instantly.",
        "solutions": [
            AISolution(
                title="Listing Q&A & Lead Qualifier",
                category=SolutionCategory.quick_win,
                problem_addressed="Leads go cold waiting for answers about price, availability and site visits.",
                how_it_works="Answers listing questions instantly on WhatsApp and books site visits, qualifying serious buyers.",
                estimated_hours_saved_weekly=8,
                estimated_cost_saved_weekly_inr=6000,
            ),
            AISolution(
                title="Property Matching Assistant",
                category=SolutionCategory.high_impact,
                problem_addressed="Agents spend hours manually matching buyer needs to available inventory.",
                how_it_works="Matches buyer budget, location and requirements against live listings automatically.",
                estimated_hours_saved_weekly=5,
                estimated_cost_saved_weekly_inr=7000,
            ),
            AISolution(
                title="Document & Follow-up Automation",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Paperwork and follow-up reminders are tracked manually across agents.",
                how_it_works="Auto-generates standard documents and schedules follow-up reminders per lead.",
                estimated_hours_saved_weekly=4,
                estimated_cost_saved_weekly_inr=2000,
            ),
        ],
        "before": [
            "Lead messages about a listing and waits for a reply",
            "Agent manually checks availability and pricing",
            "Property matching is done from memory or spreadsheets",
            "Follow-ups depend on the agent remembering",
        ],
        "after": [
            "Lead gets an instant AI response on WhatsApp",
            "Assistant qualifies the lead and books a site visit",
            "Matching listings are surfaced automatically",
            "Follow-ups are scheduled automatically; agent closes the deal",
        ],
    },
    Industry.education: {
        "summary": "Schools and coaching centers answer the same admissions "
        "and schedule questions repeatedly. AI can handle first-line "
        "queries so staff focus on teaching.",
        "solutions": [
            AISolution(
                title="Admissions & FAQ Assistant",
                category=SolutionCategory.quick_win,
                problem_addressed="Front office repeats the same admissions, fee and schedule questions.",
                how_it_works="WhatsApp assistant answers instantly from your admissions FAQ and schedule.",
                estimated_hours_saved_weekly=7,
                estimated_cost_saved_weekly_inr=3000,
            ),
            AISolution(
                title="Doubt-Solving Study Assistant",
                category=SolutionCategory.high_impact,
                problem_addressed="Students get stuck outside class hours with no one to ask.",
                how_it_works="Answers curriculum-aligned questions and points to the right chapter or teacher when needed.",
                estimated_hours_saved_weekly=4,
                estimated_cost_saved_weekly_inr=2500,
            ),
            AISolution(
                title="Attendance & Report Automation",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Attendance and progress reports are compiled manually each week.",
                how_it_works="Automatically compiles attendance and progress data into parent-ready reports.",
                estimated_hours_saved_weekly=3,
                estimated_cost_saved_weekly_inr=1500,
            ),
        ],
        "before": [
            "Parent or student calls with an admissions or schedule question",
            "Staff pause to look up and answer manually",
            "Students with doubts wait until the next class",
            "Reports are compiled by hand every week",
        ],
        "after": [
            "Parent or student messages the AI assistant anytime",
            "Routine questions are answered instantly and consistently",
            "Students get first-line help outside class hours",
            "Reports are generated automatically; staff review and send",
        ],
    },
    Industry.other: {
        "summary": "Most service businesses share the same pattern: staff "
        "time drains into repeating answers and routing routine requests. "
        "AI can absorb the repeatable layer while people handle judgment calls.",
        "solutions": [
            AISolution(
                title="Customer FAQ Assistant",
                category=SolutionCategory.quick_win,
                problem_addressed="Staff repeatedly answer the same customer questions across channels.",
                how_it_works="A WhatsApp or web assistant answers instantly from your existing information, escalating anything unusual.",
                estimated_hours_saved_weekly=5,
                estimated_cost_saved_weekly_inr=2500,
            ),
            AISolution(
                title="Internal Knowledge Search",
                category=SolutionCategory.high_impact,
                problem_addressed="Employees waste time searching documents and past emails for information that already exists.",
                how_it_works="A RAG-based search assistant answers plain-language questions from your internal documents.",
                estimated_hours_saved_weekly=4,
                estimated_cost_saved_weekly_inr=2000,
            ),
            AISolution(
                title="Report & Task Routing",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Recurring reports and task handoffs are done manually and inconsistently.",
                how_it_works="Automates recurring report generation and routes tasks to the right person automatically.",
                estimated_hours_saved_weekly=3,
                estimated_cost_saved_weekly_inr=1500,
            ),
        ],
        "before": [
            "Customer or employee asks a routine question",
            "A staff member pauses their work to answer",
            "Information is searched for manually across documents",
            "Reports and handoffs happen inconsistently",
        ],
        "after": [
            "Question goes to the AI assistant first",
            "Routine answers are handled instantly and consistently",
            "Staff search internal knowledge in plain language",
            "Reports and handoffs happen automatically; a human confirms",
        ],
    },
}


def _build_fallback_audit(payload: AuditRequest) -> AuditResponse:
    profile = _INDUSTRY_LIBRARY.get(payload.industry, _INDUSTRY_LIBRARY[Industry.other])

    summary = profile["summary"]
    if payload.business_name:
        summary = f"For {payload.business_name}: {summary}"
    if payload.biggest_bottleneck:
        summary += f" You flagged '{payload.biggest_bottleneck}' as a bottleneck — that's addressed below."

    solutions: List[AISolution] = [s.model_copy() for s in profile["solutions"]]

    # Lightly personalize the Quick Win using the visitor's own words, if given.
    if payload.common_customer_questions:
        top_q = payload.common_customer_questions[0]
        solutions[0].problem_addressed = (
            f"Staff repeatedly answer questions like \"{top_q}\"."
        )

    return AuditResponse(
        industry=payload.industry,
        executive_summary=summary,
        solutions=solutions,
        recommended_demo=payload.industry.value,
        before_after=BeforeAfter(
            before_steps=profile["before"],
            after_steps=profile["after"],
        ),
    )