"""
Engine A — Fast, LLM-Enhanced Business Audit Generator.

Design goal: respond in well under 2 seconds, always return a schema-valid
AuditResponse, and never hard-fail the demo just because no LLM API key is
configured or an API call fails.
"""

from __future__ import annotations

import os
import traceback
from typing import Dict, Any, List

from app.schemas import (
    AISolution,
    AuditRequest,
    AuditResponse,
    BeforeAfter,
    Industry,
    SolutionCategory,
)

LLM_TIMEOUT_SECONDS = 8
_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Global in-memory session audit cache shared across engines
SESSION_AUDIT_CACHE: Dict[str, Dict[str, Any]] = {}


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

async def generate_business_audit(payload: AuditRequest) -> AuditResponse:
    audit_res: AuditResponse
    
    if _llm_available():
        try:
            audit_res = await _generate_with_llm(payload)
        except Exception as exc:
            print(f"[ENGINE A LLM ERROR]: {exc}. Falling back to deterministic profile.")
            traceback.print_exc()
            audit_res = _build_fallback_audit(payload)
    else:
        audit_res = _build_fallback_audit(payload)

    # ----------------------------------------------------------------------
    # CACHE SYNCHRONIZATION FOR CHATBOT ASSISTANT
    # ----------------------------------------------------------------------
    try:
        session_id = getattr(payload, "session_id", None) or "default_session"
        clean_id = session_id.replace("_audit_assistant", "")
        
        # Convert Pydantic AuditResponse model to dictionary for the assistant
        audit_dict = audit_res.model_dump() if hasattr(audit_res, "model_dump") else audit_res.dict()
        
        # Inject business name into cache dictionary if present
        if payload.business_name:
            audit_dict["business_name"] = payload.business_name

        # Cache under both raw and normalized session keys
        SESSION_AUDIT_CACHE[clean_id] = audit_dict
        SESSION_AUDIT_CACHE[f"{clean_id}_audit_assistant"] = audit_dict
        SESSION_AUDIT_CACHE[session_id] = audit_dict
    except Exception as cache_err:
        print(f"[SESSION CACHE ERROR]: Failed to cache audit for chat assistant: {cache_err}")

    return audit_res


def _llm_available() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


# --------------------------------------------------------------------------
# LLM path (LangChain + Pydantic structured output)
# --------------------------------------------------------------------------

async def _generate_with_llm(payload: AuditRequest) -> AuditResponse:
    from langchain_core.prompts import ChatPromptTemplate

    llm = _get_chat_model()
    structured_llm = llm.with_structured_output(AuditResponse)

    tasks_str = ", ".join(payload.repetitive_tasks) if payload.repetitive_tasks else "Not provided"
    questions_str = ", ".join(payload.common_customer_questions) if payload.common_customer_questions else "Not provided"
    biz_name = payload.business_name or "the business"
    industry_str = payload.industry.value if hasattr(payload.industry, "value") else str(payload.industry)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a specialized AI solutions consultant. Given a small/medium "
                "business's operational profile, produce a realistic, highly specific audit.\n\n"
                "Strict Rules:\n"
                "1. Executive Summary: Write a 2-sentence summary tailored to {business_name} in the {industry} sector.\n"
                "2. Solutions: Produce EXACTLY 3 solutions — one 'Quick Win', one 'High Impact', and one 'Workflow Automation'.\n"
                "3. Domain Match: All problem descriptions and mechanisms MUST strictly match the {industry} sector and the user's reported tasks. NEVER include POS or sales reporting for hospitals, real estate, or HR.\n"
                "4. Workflow Steps: Produce 3-4 'before_steps' (human-only) and 3-4 'after_steps' (AI-assisted, human-confirmed) for before_after.\n"
                "5. recommended_demo MUST be set strictly to the industry key: {industry}.",
            ),
            (
                "human",
                "Business Name: {business_name}\n"
                "Industry: {industry}\n"
                "Team Size: {team_size} employees\n"
                "Repetitive Tasks: {tasks}\n"
                "Common Customer Questions: {questions}\n"
                "Biggest Bottleneck: {bottleneck}\n"
                "City: {city}",
            ),
        ]
    )

    chain = prompt | structured_llm
    result = await chain.ainvoke(
        {
            "industry": industry_str,
            "business_name": biz_name,
            "team_size": payload.team_size,
            "tasks": tasks_str,
            "questions": questions_str,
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
            model=_GROQ_MODEL,
            api_key=groq_key,
            temperature=0.3,
            timeout=LLM_TIMEOUT_SECONDS,
        )
    elif os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0.3,
            timeout=LLM_TIMEOUT_SECONDS,
        )
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.3,
            timeout=LLM_TIMEOUT_SECONDS,
        )


# --------------------------------------------------------------------------
# Deterministic fallback (no API key required — works instantly, offline)
# --------------------------------------------------------------------------

_INDUSTRY_LIBRARY = {
    Industry.cafe: {
        "summary": "Cafés lose staff time to repeating the same menu, allergen and recommendation answers. A WhatsApp-based AI assistant can absorb that load and even lift average order value.",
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
        "summary": "Restaurants juggle reservations, repeat menu questions and inconsistent service quality across shifts. AI can standardize the first response while staff focus on the table.",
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
        "summary": "Hospitals and clinics field a high volume of repetitive patient questions, OPD timing inquiries, and claims paperwork. An AI assistant reduces front-desk load while keeping clinical decisions with medical staff.",
        "solutions": [
            AISolution(
                title="Patient FAQ & OPD Appointment Assistant",
                category=SolutionCategory.quick_win,
                problem_addressed="Reception repeatedly fields the same questions about OPD timings, doctor availability, and registration paperwork.",
                how_it_works="WhatsApp/Web assistant answers OPD schedule questions and books appointments into your hospital calendar 24/7.",
                estimated_hours_saved_weekly=10,
                estimated_cost_saved_weekly_inr=5000,
            ),
            AISolution(
                title="RAG Clinical Protocol & Insurance Search Assistant",
                category=SolutionCategory.high_impact,
                problem_addressed="Nurses and admin staff waste time searching printed binders for treatment SOPs and TPA insurance policies.",
                how_it_works="Staff search clinical guidelines and TPA insurance rules in plain language to get instant cited answers.",
                estimated_hours_saved_weekly=6,
                estimated_cost_saved_weekly_inr=4500,
            ),
            AISolution(
                title="Automated Patient Onboarding & Claims Extraction Pipeline",
                category=SolutionCategory.workflow_automation,
                problem_addressed="Paper registration forms and TPA insurance approval letters are re-typed manually into HMIS software.",
                how_it_works="Multimodal OCR extracts structured patient data from form scans and pushes clean records into HMIS automatically.",
                estimated_hours_saved_weekly=8,
                estimated_cost_saved_weekly_inr=6000,
            ),
        ],
        "before": [
            "Patient calls or visits reception with a routine question",
            "Staff pause clinical/admin work to answer or check doctor availability",
            "Insurance policy lookups happen by flipping through printed binders",
            "Registration forms and TPA letters are re-typed manually into HMIS",
        ],
        "after": [
            "Patient messages the AI assistant on WhatsApp anytime for OPD info & booking",
            "Routine questions and appointments are handled automatically 24/7",
            "Staff search clinical SOPs and insurance rules in plain language",
            "Registration scans and TPA bills are extracted automatically; staff review and confirm",
        ],
    },
    Industry.hotel: {
        "summary": "Hotels get the same pre-stay and in-stay questions on repeat across every channel. AI assistants can answer instantly while staff focus on guests physically present.",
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
        "summary": "HR teams answer the same policy questions dozens of times a month. An internal assistant frees them for higher-value people work.",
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
        "summary": "Retail shops repeat the same product and stock questions constantly. AI can qualify and guide customers before a staff member ever needs to step in.",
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
        "summary": "Real estate teams lose leads to slow response times on repetitive listing questions. AI can qualify and respond instantly.",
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
        "summary": "Schools and coaching centers answer the same admissions and schedule questions repeatedly. AI can handle first-line queries so staff focus on teaching.",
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
        "summary": "Most service businesses share the same pattern: staff time drains into repeating answers and routing routine requests. AI can absorb the repeatable layer while people handle judgment calls.",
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

    # Attempt to retrieve & rank personalized solutions via RAG Solution Engine
    solutions: List[AISolution] = []
    try:
        from app.engine.solution_engine import discover_and_rank_solutions
        ranked_sols = discover_and_rank_solutions(payload)
        for r_sol in ranked_sols:
            solutions.append(
                AISolution(
                    title=r_sol.title,  # Clean title without concatenated score string
                    category=r_sol.category,
                    problem_addressed=r_sol.problem_addressed,
                    how_it_works=r_sol.how_it_works,
                    estimated_hours_saved_weekly=r_sol.estimated_hours_saved_weekly,
                    estimated_cost_saved_weekly_inr=r_sol.estimated_cost_saved_weekly_inr,
                )
            )
    except Exception as err:
        print(f"[AUDIT ENGINE WARNING]: RAG discovery fallback to static profile ({err})")
        solutions = []

    # Fallback to static industry profile if RAG returned fewer than 3 solutions
    if len(solutions) < 3:
        solutions = [s.model_copy() for s in profile["solutions"]]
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


def format_audit_response(audit_data: dict) -> str:
    """Formats audit JSON into the exact string used across UI & Chat."""
    business = audit_data.get("business_name", "Your Business")
    summary = audit_data.get("executive_summary") or audit_data.get("summary", "")
    opportunities = audit_data.get("solutions") or audit_data.get("opportunities", [])

    output = f"### Audit Complete: {business}\n\n"
    if summary:
        output += f"{summary}\n\n"
    
    if opportunities:
        output += "#### Opportunities Found:\n\n"
        for opp in opportunities:
            title = opp.get("title") or opp.get("solution_name", "")
            category = opp.get("category") or opp.get("type", "Opportunity")
            problem = opp.get("problem_addressed") or opp.get("problem", "")
            how = opp.get("how_it_works") or opp.get("solution", "")
            if isinstance(how, list):
                how = " ".join(how)
            
            hours = opp.get("estimated_hours_saved_weekly") or opp.get("time_saved", "")
            cost = opp.get("estimated_cost_saved_weekly_inr") or opp.get("money_saved", "")
            
            impact_str = ""
            if hours:
                impact_str += f"~{hours} hrs/week saved"
            if cost:
                impact_str += f" | ~₹{cost:,}/week saved" if isinstance(cost, (int, float)) else f" | {cost}"

            output += (
                f"**{title}** (`{category}`)\n"
                f"* **Problem:** {problem}\n"
                f"* **How it works:** {how}\n"
                f"* **Impact:** {impact_str.strip(' |')}\n\n"
            )
    return output.strip()