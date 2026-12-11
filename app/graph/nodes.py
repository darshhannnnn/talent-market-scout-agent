"""Graph nodes for Talent Market Scout (HITL clarity + downstream stubs)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from app.graph.state import ScoutState
from app.llm import get_llm
from app.schemas.clarity import ClarityAssessment, IntakeParse

# TEST STUB configuration: replace with real Adzuna API fetching in a later milestone.
STUB_POSTING_COUNT: int = 35
MAX_CLARIFICATION_ROUNDS: int = 2

_VAGUE_ROLES: frozenset[str] = frozenset({"engineer", "developer", "manager", "analyst"})

_ROLE_ASSUMPTIONS: dict[str, str] = {
    "engineer": "Software Engineer",
    "developer": "Software Developer",
    "manager": "Engineering Manager",
    "analyst": "Data Analyst",
}

_US_STATE_NAMES: frozenset[str] = frozenset(
    {
        "alabama",
        "alaska",
        "arizona",
        "arkansas",
        "california",
        "colorado",
        "connecticut",
        "delaware",
        "florida",
        "georgia",
        "hawaii",
        "idaho",
        "illinois",
        "indiana",
        "iowa",
        "kansas",
        "kentucky",
        "louisiana",
        "maine",
        "maryland",
        "massachusetts",
        "michigan",
        "minnesota",
        "mississippi",
        "missouri",
        "montana",
        "nebraska",
        "nevada",
        "new hampshire",
        "new jersey",
        "new mexico",
        "new york",
        "north carolina",
        "north dakota",
        "ohio",
        "oklahoma",
        "oregon",
        "pennsylvania",
        "rhode island",
        "south carolina",
        "south dakota",
        "tennessee",
        "texas",
        "utah",
        "vermont",
        "virginia",
        "washington",
        "west virginia",
        "wisconsin",
        "wyoming",
    }
)

_INTAKE_SYSTEM_PROMPT = (
    "You parse a raw job-market search request into structured fields: "
    "role, location, seniority, work_mode, and currency (any may be null if not stated).\n"
    "Rules:\n"
    "- Extract natural-language phrasings accurately (e.g., 'data analyst in Pune' -> "
    "role='data analyst', location='Pune').\n"
    "- Keep location strictly as a geographic place (city, metro, state, or country). "
    "NEVER put work-mode words (remote, hybrid, onsite) into location.\n"
    "- Put remote/hybrid/onsite into work_mode (lowercase)."
)

_ASSESS_SYSTEM_PROMPT = (
    "You evaluate job-market search requests for specificity before calling a jobs API. "
    "Decide if BOTH role and location are specific enough to query a jobs API.\n"
    "Rules:\n"
    "- Generic single-word roles like 'Engineer', 'Developer', 'Manager', or 'Analyst' are ambiguous "
    "because the discipline/specialization is missing (is_clear=False).\n"
    "- If location is missing/null, or is a broad region like an entire US state alone (e.g., 'Texas', 'California'), "
    "the request is ambiguous (is_clear=False) and you must ask for a specific city/metro.\n"
    "- Specific combinations like 'Data Analyst, Bangalore', 'data analyst in Pune', or 'Backend Engineer, Austin' "
    "are clear (is_clear=True).\n"
    "- Keep location strictly as a geographic place; put remote/hybrid/onsite only in work_mode.\n"
    "- If ambiguous (is_clear=False), return 1 to 3 concise, targeted clarification questions.\n"
    "- If clear (is_clear=True), return an empty questions list.\n"
    "- Extract role, location, seniority, work_mode, and currency whenever stated or clearly implied."
)

_CLARIFY_SYSTEM_PROMPT = (
    "You update a job-market search request after receiving user clarification answers. "
    "Extract and refine role, location, seniority, work_mode, and currency using the original request, "
    "the questions asked, and all user answers so far.\n"
    "- The user's latest answer ALWAYS wins for role, location, seniority, work_mode, and currency.\n"
    "- Keep location strictly as a geographic place (city, metro, state, or country). "
    "NEVER put work-mode words (remote, hybrid, onsite) into location; put them in work_mode (lowercase) instead. "
    "For example, 'mumbai, remote' -> location='Mumbai', work_mode='remote'.\n"
    "- Flag conflicts: if any answer contradicts or does not fit the original request "
    "(e.g., a city outside the originally stated state or country such as 'Mumbai' when the request said 'Texas', "
    "or a discipline unrelated to the original role), set has_conflict=True and add a concise item to conflicts "
    "stating the original value, the answer given, and the value used. Otherwise set has_conflict=False and conflicts=[].\n"
    "- Do NOT mark is_clear=False or ask follow-up questions solely because an answer conflicts with the original request: "
    "if the latest answer supplies a specific role and specific location, set is_clear=True.\n"
    "- Set is_clear=True only if BOTH role (specific discipline, not just 'Engineer'/'Developer'/'Manager'/'Analyst') "
    "and location (specific city/metro, not missing and not just a US state name) are now clear.\n"
    "- If answers are still vague or incomplete, set is_clear=False and provide 1 to 3 targeted follow-up questions."
)


def _heuristic_clarity(role: str | None, location: str | None) -> ClarityAssessment:
    """Deterministic fallback clarity check when the LLM call is unavailable."""
    role_clean = (role or "").strip() or None
    loc_clean = (location or "").strip() or None
    questions: list[str] = []

    if not role_clean or role_clean.lower() in _VAGUE_ROLES:
        questions.append(
            f"What specific specialization and seniority are you targeting for '{role_clean or 'this role'}'?"
        )
    if not loc_clean or loc_clean.lower() in _US_STATE_NAMES:
        questions.append(
            f"Which specific city/metro area in '{loc_clean or 'your target region'}' (or remote) should we search?"
        )

    questions = questions[:3]
    return ClarityAssessment(
        is_clear=len(questions) == 0,
        role=role_clean,
        location=loc_clean,
        questions=questions,
    )


def _normalize_answers(raw: Any) -> list[str]:
    """Convert interrupt resume payload into a list of answer strings."""
    if isinstance(raw, list):
        return [str(item).strip() for item in raw]
    if isinstance(raw, dict):
        if "answers" in raw and isinstance(raw["answers"], list):
            return [str(item).strip() for item in raw["answers"]]
        return [f"{k}: {v}".strip() for k, v in raw.items()]
    if raw is None:
        return []
    return [str(raw).strip()]


def _apply_assumptions(
    role: str | None,
    location: str | None,
    seniority: str | None,
    work_mode: str | None,
    currency: str | None,
) -> tuple[dict[str, str | None], list[str]]:
    """Fill remaining vague/missing fields with sensible stated assumptions after max rounds."""
    assumptions: list[str] = []
    final_role = (role or "").strip() or None
    final_location = (location or "").strip() or None
    final_seniority = seniority
    final_work_mode = work_mode
    final_currency = currency

    if not final_role or final_role.lower() in _VAGUE_ROLES:
        assumed_role = _ROLE_ASSUMPTIONS.get((final_role or "").lower(), "Software Engineer")
        assumptions.append(f"role assumed '{assumed_role}' (from '{final_role or 'unspecified'}')")
        final_role = assumed_role

    if not final_location:
        final_location = "Remote"
        assumptions.append("location assumed 'Remote'")
    elif final_location.lower() in _US_STATE_NAMES:
        assumptions.append(f"location kept as statewide search across '{final_location}'")

    if not final_seniority:
        final_seniority = "Mid-level"
        assumptions.append("seniority assumed 'Mid-level'")

    if not final_work_mode:
        final_work_mode = "Any"
        assumptions.append("work_mode assumed 'Any'")

    if not final_currency:
        final_currency = "USD"
        assumptions.append("currency assumed 'USD'")

    return (
        {
            "role": final_role,
            "location": final_location,
            "seniority": final_seniority,
            "work_mode": final_work_mode,
            "currency": final_currency,
        },
        assumptions,
    )


def _fallback_comma_parse(raw: str) -> IntakeParse:
    """Split raw 'role, location' on the first comma when LLM intake parsing fails."""
    text = raw.strip()
    if "," in text:
        role_part, location_part = text.split(",", 1)
        role = role_part.strip() or None
        location = location_part.strip() or None
    else:
        role = text or None
        location = None
    return IntakeParse(role=role, location=location)


def intake(state: ScoutState) -> dict:
    """Parse raw request into structured fields via LLM with comma-split fallback."""
    raw = state.get("request_raw", "").strip()
    notes: list[str] = []

    try:
        structured_llm = get_llm().with_structured_output(IntakeParse)
        parsed = structured_llm.invoke(
            [
                SystemMessage(content=_INTAKE_SYSTEM_PROMPT),
                HumanMessage(content=f"Request: {raw!r}"),
            ]
        )
        if not isinstance(parsed, IntakeParse):
            parsed = IntakeParse.model_validate(parsed)
    except Exception as exc:
        notes.append(
            f"intake: LLM parse failed ({type(exc).__name__}); used comma-split fallback"
        )
        parsed = _fallback_comma_parse(raw)

    notes.append(
        f"intake: parsed role={parsed.role!r}, location={parsed.location!r}, "
        f"seniority={parsed.seniority!r}, work_mode={parsed.work_mode!r}, currency={parsed.currency!r}"
    )

    updates: dict[str, Any] = {
        "role": parsed.role,
        "location": parsed.location,
        "retry_count": state.get("retry_count", 0),
        "clarification_round": state.get("clarification_round", 0),
        "run_notes": notes,
    }
    if parsed.seniority is not None:
        updates["seniority"] = parsed.seniority
    if parsed.work_mode is not None:
        updates["work_mode"] = parsed.work_mode
    if parsed.currency is not None:
        updates["currency"] = parsed.currency
    return updates


def assess_clarity(state: ScoutState) -> dict:
    """Assess role and location specificity via LLM structured output with heuristic fallback."""
    role = state.get("role")
    location = state.get("location")
    notes: list[str] = []

    try:
        structured_llm = get_llm().with_structured_output(ClarityAssessment)
        prompt = (
            f"Raw request: {state.get('request_raw', '')!r}\n"
            f"Parsed role: {role!r}\n"
            f"Parsed location: {location!r}\n"
            f"Parsed work_mode: {state.get('work_mode')!r}"
        )
        assessment = structured_llm.invoke(
            [
                SystemMessage(content=_ASSESS_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        if not isinstance(assessment, ClarityAssessment):
            assessment = ClarityAssessment.model_validate(assessment)
    except Exception as exc:
        notes.append(f"assess_clarity: LLM call failed ({type(exc).__name__}); used deterministic fallback")
        assessment = _heuristic_clarity(role, location)

    effective_role = assessment.role or role
    effective_location = assessment.location or location
    questions = list(assessment.questions[:3])

    # Location is required to query the jobs API; missing location is always ambiguous.
    if not effective_location:
        assessment.is_clear = False
        if not questions:
            questions = [
                "Which specific city or metropolitan area would you like to search?"
            ]
    elif not assessment.is_clear and not questions:
        questions = _heuristic_clarity(effective_role, effective_location).questions or [
            "Could you specify the exact job title specialization and target city?"
        ]
    if assessment.is_clear:
        questions = []

    status = "clear" if not questions else "ambiguous"
    notes.append(f"assess_clarity: marked {status} ({len(questions)} question(s))")

    updates: dict[str, Any] = {
        "role": effective_role,
        "location": effective_location,
        "clarification_questions": questions,
        "run_notes": notes,
    }
    if assessment.seniority is not None:
        updates["seniority"] = assessment.seniority
    if assessment.work_mode is not None:
        updates["work_mode"] = assessment.work_mode
    if assessment.currency is not None:
        updates["currency"] = assessment.currency
    return updates


def clarify(state: ScoutState) -> dict:
    """Pause via interrupt() for user answers, then update search fields via LLM."""
    # Keep everything before interrupt() pure and side-effect free because LangGraph
    # re-executes the node from the top when Command(resume=...) is invoked.
    questions = list(state.get("clarification_questions") or [])
    raw_answers = interrupt({"questions": questions})

    new_answers = _normalize_answers(raw_answers)
    existing_answers = list(state.get("clarification_answers") or [])
    all_answers = existing_answers + new_answers
    next_round = state.get("clarification_round", 0) + 1

    role = state.get("role")
    location = state.get("location")
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    currency = state.get("currency")
    notes: list[str] = [
        f"clarify (round {next_round}): received {len(new_answers)} answer(s)"
    ]

    try:
        structured_llm = get_llm().with_structured_output(ClarityAssessment)
        prompt = (
            f"Original request: {state.get('request_raw', '')!r}\n"
            f"Current fields: role={role!r}, location={location!r}, "
            f"seniority={seniority!r}, work_mode={work_mode!r}, currency={currency!r}\n"
            f"Questions asked: {questions!r}\n"
            f"All answers so far: {all_answers!r}"
        )
        assessment = structured_llm.invoke(
            [
                SystemMessage(content=_CLARIFY_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        if not isinstance(assessment, ClarityAssessment):
            assessment = ClarityAssessment.model_validate(assessment)
    except Exception as exc:
        notes.append(f"clarify: LLM extraction failed ({type(exc).__name__}); used fallback")
        joined = ", ".join(a for a in new_answers if a)
        if "," in joined:
            r_part, l_part = joined.split(",", 1)
            role = r_part.strip() or role
            location = l_part.strip() or location
        assessment = _heuristic_clarity(role, location)

    updated_role = assessment.role or role
    updated_location = assessment.location or location
    updated_seniority = assessment.seniority if assessment.seniority is not None else seniority
    updated_work_mode = assessment.work_mode if assessment.work_mode is not None else work_mode
    updated_currency = assessment.currency if assessment.currency is not None else currency

    if assessment.has_conflict or assessment.conflicts:
        conflict_detail = "; ".join(assessment.conflicts) if assessment.conflicts else "answer contradicted original request"
        notes.append(
            f"clarify conflict detected: {conflict_detail} "
            f"(original role={role!r}, original location={location!r}; "
            f"answers={new_answers!r}; used role={updated_role!r}, location={updated_location!r})"
        )

    next_questions: list[str] = []
    if not assessment.is_clear:
        if next_round < MAX_CLARIFICATION_ROUNDS:
            next_questions = list(assessment.questions[:3]) or _heuristic_clarity(
                updated_role, updated_location
            ).questions or ["Please clarify the exact role specialization and target city."]
            notes.append(
                f"clarify (round {next_round}): still ambiguous; asking {len(next_questions)} follow-up question(s)"
            )
        else:
            assumed_fields, assumptions = _apply_assumptions(
                updated_role,
                updated_location,
                updated_seniority,
                updated_work_mode,
                updated_currency,
            )
            updated_role = assumed_fields["role"]
            updated_location = assumed_fields["location"]
            updated_seniority = assumed_fields["seniority"]
            updated_work_mode = assumed_fields["work_mode"]
            updated_currency = assumed_fields["currency"]
            notes.append(
                "clarify (round 2 limit reached): proceeding with stated assumptions: "
                + "; ".join(assumptions)
            )

    return {
        "role": updated_role,
        "location": updated_location,
        "seniority": updated_seniority,
        "work_mode": updated_work_mode,
        "currency": updated_currency,
        "clarification_answers": all_answers,
        "clarification_questions": next_questions,
        "clarification_round": next_round,
        "run_notes": notes,
    }


def plan_search(state: ScoutState) -> dict:
    """Create a stub search plan from parsed role and location."""
    plan = {
        "what": state.get("role") or "",
        "where": state.get("location") or "",
        "broadening_level": state.get("retry_count", 0),
    }
    return {
        "search_plan": plan,
        "run_notes": [
            f"plan_search: created plan for what={plan['what']!r}, where={plan['where']!r}"
        ],
    }


def fetch_postings(state: ScoutState) -> dict:
    """TEST STUB: return a configurable fake count of job postings."""
    count = max(0, int(STUB_POSTING_COUNT))
    role = state.get("role") or "Unknown Role"
    location = state.get("location") or "Unknown Location"
    fake_postings = [
        {"id": f"stub-{i + 1}", "title": role, "location": location, "_stub": True}
        for i in range(count)
    ]
    return {
        "postings": fake_postings,
        "fetched_count": len(fake_postings),
        "run_notes": [
            f"fetch_postings [TEST STUB]: returned {len(fake_postings)} fake postings"
        ],
    }


def clean_dedupe(state: ScoutState) -> dict:
    """Stub cleaning and deduplication step computing unique and relevant counts."""
    postings = state.get("postings", [])
    count = len(postings)
    return {
        "unique_count": count,
        "relevant_count": count,
        "run_notes": [f"clean_dedupe: unique_count={count}, relevant_count={count}"],
    }


def broaden_search(state: ScoutState) -> dict:
    """Increment retry_count and widen the stub search plan for another fetch pass."""
    next_retry = state.get("retry_count", 0) + 1
    plan = dict(state.get("search_plan") or {})
    plan["broadening_level"] = next_retry
    return {
        "retry_count": next_retry,
        "search_plan": plan,
        "run_notes": [f"broaden_search: incremented retry_count to {next_retry}"],
    }


def analyse(state: ScoutState) -> dict:
    """Stub market analysis step summarizing relevant posting counts."""
    relevant = state.get("relevant_count", 0)
    analysis = {
        "relevant_count": relevant,
        "role": state.get("role"),
        "location": state.get("location"),
        "stub": True,
    }
    return {
        "analysis": analysis,
        "run_notes": [f"analyse: analyzed {relevant} posting(s)"],
    }


def write_brief(state: ScoutState) -> dict:
    """Stub brief writer assembling the initial final_report payload."""
    analysis = state.get("analysis") or {}
    report = {
        "headline": f"Market Brief (Stub): {state.get('role')} in {state.get('location')}",
        "relevant_count": analysis.get("relevant_count", 0),
        "stub": True,
    }
    return {
        "final_report": report,
        "run_notes": ["write_brief: drafted stub market brief"],
    }


def render_outputs(state: ScoutState) -> dict:
    """Stub output renderer marking the final_report as rendered."""
    report = dict(state.get("final_report") or {})
    report["rendered"] = True
    return {
        "final_report": report,
        "run_notes": ["render_outputs: rendered stub final report"],
    }
