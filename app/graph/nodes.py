"""Graph nodes for Talent Market Scout (HITL clarity + downstream stubs)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from app.config import load_adzuna_settings
from app.graph.state import ScoutState
from app.llm import get_llm
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.search_plan import SearchPlan
from app.tools.jobs_api import search_jobs

MAX_CLARIFICATION_ROUNDS: int = 2
MAX_TOOL_ROUNDS: int = 6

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

_PLAN_SYSTEM_PROMPT = (
    "You build a structured Adzuna job search plan from a clarified talent market request.\n"
    "Rules:\n"
    "- Infer the two-letter lowercase Adzuna country code from location "
    "(e.g., Bangalore/Pune/Mumbai/India -> 'in'; Austin/Texas/New York/US -> 'us'; London/UK -> 'gb'; "
    "Toronto/Canada -> 'ca'; Sydney/Australia -> 'au').\n"
    "- Provide 3 to 5 realistic job title_variants suitable for querying Adzuna.\n"
    "- Adzuna has NO dedicated seniority or work_mode filter parameter, so when seniority or work_mode "
    "is specified (other than 'Any'), inject them as keywords into the title_variants (for example, "
    "'Senior Backend Engineer', 'Backend Engineer remote').\n"
    "- Set max_days_old=30 and target_postings=100 unless broadened."
)

_FETCH_SYSTEM_PROMPT = (
    "You retrieve live job postings using the search_jobs tool according to the provided SearchPlan.\n"
    "Coverage and budget rules (MUST follow):\n"
    "1. Search page=1 of EVERY title_variant in SearchPlan BEFORE requesting page > 1 for any variant.\n"
    "2. On the first pass (page=1), split target_postings across variants using "
    "results_per_page = per_variant_budget (provided in the prompt, capped at 50).\n"
    "3. Only AFTER every title_variant has had page=1, if accumulated postings < target_postings, "
    "fetch page=2+ of the highest-yield variants (those with the largest total_count) using the remaining budget.\n"
    "4. Stop calling tools once all variants have had page=1 AND either target_postings is reached "
    "or no high-yield variants have remaining pages."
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


_IN_LOCATIONS = frozenset(
    {"india", "bangalore", "bengaluru", "pune", "mumbai", "hyderabad", "delhi", "chennai", "noida", "gurgaon"}
)
_GB_LOCATIONS = frozenset({"uk", "united kingdom", "london", "manchester", "birmingham", "edinburgh"})
_US_HINTS = _US_STATE_NAMES | frozenset(
    {"usa", "us", "united states", "austin", "dallas", "houston", "san francisco", "new york", "seattle", "boston", "chicago"}
)


def _infer_country_code(location: str | None) -> str:
    """Infer a default Adzuna country code from location text."""
    loc = (location or "").lower()
    if any(token in loc for token in _IN_LOCATIONS):
        return "in"
    if any(token in loc for token in _GB_LOCATIONS):
        return "gb"
    if any(token in loc for token in _US_HINTS):
        return "us"
    try:
        return load_adzuna_settings().adzuna_default_country.lower()
    except Exception:
        return "in"


def _inject_keyword_variants(
    variants: list[str], seniority: str | None, work_mode: str | None
) -> list[str]:
    """Ensure seniority/work_mode keywords appear in variants since Adzuna lacks native filters."""
    # Seniority and work_mode have no Adzuna API filter parameters, so append them as keywords.
    keywords: list[str] = []
    if seniority and seniority.lower() not in {"any", "unspecified"}:
        keywords.append(seniority.strip())
    if work_mode and work_mode.lower() not in {"any", "unspecified"}:
        keywords.append(work_mode.strip())

    cleaned = [v.strip() for v in variants if v and v.strip()]
    if not keywords or not cleaned:
        return cleaned[:5]

    joined_lower = " ".join(cleaned).lower()
    missing_kw = [kw for kw in keywords if kw.lower() not in joined_lower]
    if missing_kw:
        augmented = f"{cleaned[0]} {' '.join(missing_kw)}".strip()
        if len(cleaned) < 5:
            cleaned.insert(1 if len(cleaned) > 1 else 0, augmented)
        else:
            cleaned[-1] = augmented
    return cleaned[:5]


def _fallback_search_plan(state: ScoutState) -> SearchPlan:
    """Build a deterministic SearchPlan when LLM planning is unavailable."""
    role = (state.get("role") or "Software Engineer").strip()
    location = (state.get("location") or "Bangalore").strip()
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    country = _infer_country_code(location)

    base_variants = [
        role,
        f"{role} Specialist",
        f"{role} Associate",
    ]
    # Seniority and work_mode have no Adzuna API filter; add them as title_variant keywords.
    variants = _inject_keyword_variants(base_variants, seniority, work_mode)
    while len(variants) < 3:
        variants.append(f"{role} Jobs")

    return SearchPlan(
        country=country,
        title_variants=variants[:5],
        location=location,
        max_days_old=30,
        target_postings=100,
        work_mode=work_mode,
        seniority=seniority,
        broadening_level=state.get("retry_count", 0),
    )


def plan_search(state: ScoutState) -> dict:
    """Generate a structured SearchPlan via LLM with deterministic fallback."""
    role = state.get("role")
    location = state.get("location")
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    answers = state.get("clarification_answers") or []
    retry_count = state.get("retry_count", 0)
    notes: list[str] = []

    try:
        structured_llm = get_llm().with_structured_output(SearchPlan)
        prompt = (
            f"Role: {role!r}\n"
            f"Location: {location!r}\n"
            f"Seniority: {seniority!r}\n"
            f"Work mode: {work_mode!r}\n"
            f"Clarification answers: {answers!r}\n"
            f"Broadening level: {retry_count}"
        )
        plan = structured_llm.invoke(
            [
                SystemMessage(content=_PLAN_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        if not isinstance(plan, SearchPlan):
            plan = SearchPlan.model_validate(plan)
    except Exception as exc:
        notes.append(f"plan_search: LLM call failed ({type(exc).__name__}); used deterministic fallback")
        plan = _fallback_search_plan(state)

    # Seniority and work_mode have no Adzuna API filter; ensure variants include those keywords.
    plan.title_variants = _inject_keyword_variants(
        plan.title_variants,
        plan.seniority or seniority,
        plan.work_mode or work_mode,
    )
    if len(plan.title_variants) < 3:
        base = role or (plan.title_variants[0] if plan.title_variants else "Engineer")
        for extra in (f"{base} Specialist", f"{base} Lead", base):
            if len(plan.title_variants) >= 3:
                break
            if extra not in plan.title_variants:
                plan.title_variants.append(extra)

    plan.broadening_level = retry_count
    plan_dict = plan.model_dump()
    notes.append(
        f"plan_search: country={plan.country!r}, location={plan.location!r}, "
        f"variants={plan.title_variants!r}"
    )
    return {
        "search_plan": plan_dict,
        "run_notes": notes,
    }


def _execute_search_call(args: dict[str, Any]) -> dict[str, Any]:
    """Invoke search_jobs tool safely, capturing validation or runtime failures."""
    try:
        result = search_jobs.invoke(args)
        if isinstance(result, dict):
            return result
        return {"ok": False, "error": "unexpected non-dict tool result", "postings": []}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "postings": []}


def _record_variant_stats(
    variant_stats: dict[str, dict[str, Any]],
    what: str,
    page: int,
    returned: int,
    total_available: int,
) -> None:
    """Accumulate per-variant fetch statistics without deduplicating."""
    entry = variant_stats.setdefault(
        what,
        {"pages": set(), "returned": 0, "total_available": 0},
    )
    entry["pages"].add(page)
    entry["returned"] += returned
    entry["total_available"] = max(entry["total_available"], total_available)


def fetch_postings(state: ScoutState) -> dict:
    """Retrieve live Adzuna postings enforcing all-variant page-1 coverage and budget split."""
    plan = dict(state.get("search_plan") or {})
    existing_postings = list(state.get("postings") or [])
    collected_postings: list[dict[str, Any]] = []
    notes: list[str] = []

    country = str(plan.get("country") or _infer_country_code(state.get("location")))
    where = str(plan.get("location") or state.get("location") or "")
    raw_variants = list(plan.get("title_variants") or [state.get("role") or ""])
    variants = [v.strip() for v in raw_variants if v and v.strip()]
    max_days_old = int(plan.get("max_days_old") or 30)
    target_postings = max(1, int(plan.get("target_postings") or 100))

    num_variants = max(1, len(variants))
    per_variant_budget = max(1, min(50, target_postings // num_variants))
    expected_keys = {v.lower(): v for v in variants}
    queried_variants: set[str] = set()
    variant_stats: dict[str, dict[str, Any]] = {
        v: {"pages": set(), "returned": 0, "total_available": 0} for v in variants
    }

    messages: list[Any] = [
        SystemMessage(content=_FETCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Execute searches for this SearchPlan:\n"
                + json.dumps(
                    {
                        "country": country,
                        "location": where,
                        "title_variants": variants,
                        "max_days_old": max_days_old,
                        "target_postings": target_postings,
                        "per_variant_budget": per_variant_budget,
                        "already_accumulated": len(existing_postings),
                        "broadening_level": plan.get("broadening_level", 0),
                    }
                )
            )
        ),
    ]

    used_fallback = False
    tool_calls_count = 0
    tool_failures = 0
    total_skipped_malformed = 0

    def _run_and_record(
        what: str,
        page: int,
        rpp: int,
        note_prefix: str,
        call_where: str = where,
        call_country: str = country,
        call_max_days: int = max_days_old,
    ) -> dict[str, Any]:
        nonlocal tool_calls_count, tool_failures, total_skipped_malformed
        tool_calls_count += 1
        args = {
            "what": what,
            "where": call_where,
            "country": call_country,
            "max_days_old": call_max_days,
            "page": page,
            "results_per_page": min(max(1, rpp), 50),
        }
        result = _execute_search_call(args)
        canonical_what = expected_keys.get(what.strip().lower(), what.strip())
        if what.strip():
            queried_variants.add(what.strip().lower())

        if result.get("ok"):
            new_batch = list(result.get("postings") or [])
            total_avail = int(result.get("total_count") or 0)
            collected_postings.extend(new_batch)
            total_skipped_malformed += int(result.get("skipped_malformed") or 0)
            _record_variant_stats(
                variant_stats, canonical_what, page, len(new_batch), total_avail
            )
            notes.append(
                f"{note_prefix}: search_jobs(what={what!r}, where={call_where!r}, "
                f"country={call_country!r}, page={page}, results_per_page={args['results_per_page']}) "
                f"-> returned {len(new_batch)}/{total_avail}"
            )
        else:
            tool_failures += 1
            _record_variant_stats(variant_stats, canonical_what, page, 0, 0)
            notes.append(
                f"{note_prefix} error: search_jobs(what={what!r}, page={page}) -> {result.get('error')}"
            )
        return result

    try:
        llm_with_tools = get_llm().bind_tools([search_jobs])
    except Exception as exc:
        notes.append(f"fetch_postings: LLM initialization failed ({type(exc).__name__}); using variant fallback")
        llm_with_tools = None
        used_fallback = True

    if llm_with_tools is not None:
        for round_idx in range(MAX_TOOL_ROUNDS):
            try:
                ai_msg = llm_with_tools.invoke(messages)
            except Exception as exc:
                notes.append(f"fetch_postings: LLM tool loop failed ({type(exc).__name__}); falling back")
                if round_idx == 0:
                    used_fallback = True
                break

            calls = getattr(ai_msg, "tool_calls", None) or []
            if not calls:
                if round_idx == 0:
                    notes.append("fetch_postings: LLM requested no tool calls; using deterministic variant fallback")
                    used_fallback = True
                break

            messages.append(ai_msg)
            for idx, call in enumerate(calls):
                call_id = str(call.get("id") or f"call_{round_idx}_{idx}")
                call_name = str(call.get("name") or "search_jobs")
                call_args = dict(call.get("args") or {})

                if call_name != "search_jobs":
                    tool_calls_count += 1
                    tool_failures += 1
                    err_payload = {"ok": False, "error": f"Unknown tool: {call_name}"}
                    notes.append(f"fetch_postings tool error: unknown tool {call_name!r}")
                    messages.append(
                        ToolMessage(
                            content=json.dumps(err_payload),
                            tool_call_id=call_id,
                            name=call_name,
                        )
                    )
                    continue

                req_what = str(call_args.get("what") or "").strip()
                req_page = max(1, int(call_args.get("page") or 1))
                unqueried_now = [v for v in variants if v.lower() not in queried_variants]

                # Enforce coverage rule: all title_variants must have page 1 before paging deeper.
                if req_page > 1 and unqueried_now:
                    blocked_msg = (
                        f"Blocked premature page={req_page} for {req_what!r}: "
                        f"query page=1 of remaining variants {unqueried_now} first."
                    )
                    notes.append(f"fetch_postings coverage guard: {blocked_msg}")
                    messages.append(
                        ToolMessage(
                            content=json.dumps({"ok": False, "error": blocked_msg}),
                            tool_call_id=call_id,
                            name=call_name,
                        )
                    )
                    continue

                requested_rpp = min(max(1, int(call_args.get("results_per_page") or per_variant_budget)), 50)
                if req_page == 1:
                    enforced_rpp = min(requested_rpp, per_variant_budget)
                else:
                    remaining_budget = max(1, target_postings - len(collected_postings))
                    enforced_rpp = min(requested_rpp, remaining_budget, 50)

                result = _run_and_record(
                    what=req_what,
                    page=req_page,
                    rpp=enforced_rpp,
                    note_prefix="fetch_postings tool call",
                    call_where=str(call_args.get("where") or where),
                    call_country=str(call_args.get("country") or country),
                    call_max_days=int(call_args.get("max_days_old") or max_days_old),
                )

                remaining_after = max(0, target_postings - len(collected_postings))
                unqueried_after = [v for v in variants if v.lower() not in queried_variants]
                summary = {
                    "ok": bool(result.get("ok")),
                    "what": req_what,
                    "where": call_args.get("where") or where,
                    "country": call_args.get("country") or country,
                    "page": req_page,
                    "results_per_page": enforced_rpp,
                    "total_count": result.get("total_count", 0),
                    "returned_count": len(result.get("postings") or []),
                    "skipped_malformed": result.get("skipped_malformed", 0),
                    "collected_this_pass": len(collected_postings),
                    "remaining_budget": remaining_after,
                    "unqueried_variants": unqueried_after,
                    "error": result.get("error"),
                }
                messages.append(
                    ToolMessage(
                        content=json.dumps(summary),
                        tool_call_id=call_id,
                        name=call_name,
                    )
                )

            all_covered = all(v.lower() in queried_variants for v in variants)
            if all_covered and len(collected_postings) >= target_postings:
                break

    if used_fallback:
        for variant in variants:
            _run_and_record(
                what=variant,
                page=1,
                rpp=per_variant_budget,
                note_prefix="fetch_postings fallback call",
            )
    else:
        # Enforce coverage top-up deterministically for any variant never queried during the LLM loop.
        unqueried = [v for v in variants if v.lower() not in queried_variants]
        if unqueried:
            notes.append(
                f"fetch_postings coverage top-up: querying page=1 for missed variant(s): {unqueried!r}"
            )
            for variant in unqueried:
                _run_and_record(
                    what=variant,
                    page=1,
                    rpp=per_variant_budget,
                    note_prefix="fetch_postings coverage top-up call",
                )

    for variant_name, stats in variant_stats.items():
        pages_count = len(stats["pages"])
        notes.append(
            f"fetch_postings variant stats: variant={variant_name!r}, "
            f"pages={pages_count}, returned={stats['returned']}, "
            f"total_available={stats['total_available']}"
        )

    all_postings = existing_postings + collected_postings
    notes.append(
        f"fetch_postings summary: tool_calls={tool_calls_count}, failures={tool_failures}, "
        f"skipped_malformed={total_skipped_malformed}, added={len(collected_postings)}, total={len(all_postings)}"
    )
    return {
        "postings": all_postings,
        "fetched_count": len(all_postings),
        "run_notes": notes,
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
    """Increment retry_count and widen SearchPlan parameters for another fetch pass."""
    next_retry = state.get("retry_count", 0) + 1
    plan = dict(state.get("search_plan") or {})
    plan["broadening_level"] = next_retry
    plan["max_days_old"] = min(90, max(int(plan.get("max_days_old") or 30), 30) + 30)

    base_role = (state.get("role") or "").strip()
    variants = list(plan.get("title_variants") or [])
    if base_role and base_role not in variants:
        variants.insert(0, base_role)
    plan["title_variants"] = variants[:5]

    return {
        "retry_count": next_retry,
        "search_plan": plan,
        "run_notes": [
            f"broaden_search: incremented retry_count to {next_retry}, max_days_old={plan['max_days_old']}"
        ],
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
