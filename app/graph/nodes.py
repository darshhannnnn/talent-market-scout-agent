"""Graph nodes for Talent Market Scout (HITL clarity + downstream stubs)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Overwrite, interrupt

from app.config import MIN_POSTINGS, is_memory_enabled, load_adzuna_settings
from app.graph.state import ScoutState
from app.llm import get_llm
from app.memory import (
    DEFAULT_USER_ID,
    consume_snapshot_warning,
    load_preferences_from_store,
    normalize_country,
    normalize_currency,
    save_preferences_to_store,
)
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import (
    BriefNarrative,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from app.schemas.search_plan import SearchPlan
from app.services.confidence import compute_confidence
from app.services.demand_analysis import analyze_demand
from app.services.job_cleaning import clean_postings, filter_title_variants, sample_rejected_titles
from app.services.outlook import compute_hiring_outlook
from app.services.salary_analysis import analyze_salaries
from app.services.skill_aliases import extract_skills_keywords
from app.services.skill_analysis import (
    analyze_skills,
    extract_skills_batch,
    merge_batch_skill_results,
)
from app.tools.jobs_api import search_jobs

OUTPUTS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "outputs"

MAX_CLARIFICATION_ROUNDS: int = 2
MAX_TOOL_ROUNDS: int = 6
FIXED_RESULTS_PER_PAGE: int = 25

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
    "role, location, seniority, work_mode, currency, currency_explicit, default_country, and country_explicit "
    "(any optional field may be null if not stated).\n"
    "Rules:\n"
    "- Extract natural-language phrasings accurately (e.g., 'data analyst in Pune' -> "
    "role='data analyst', location='Pune').\n"
    "- Keep location strictly as a geographic place (city, metro, state, or country). "
    "NEVER put work-mode words (remote, hybrid, onsite) into location.\n"
    "- Put remote/hybrid/onsite into work_mode (lowercase).\n"
    "- Set currency and currency_explicit=True ONLY when the user explicitly asks for or names a salary currency "
    "(e.g., 'in USD', 'salary in INR'). If not explicitly asked, leave currency=null and currency_explicit=False.\n"
    "- Set default_country and country_explicit=True ONLY when the user explicitly specifies a target/default country code "
    "(e.g., 'country gb', 'default country us'). Do NOT set default_country just from a city or state name."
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
    "- Extract role, seniority, work_mode, and location whenever stated. Set currency (currency_explicit=True) "
    "ONLY when the user explicitly asks for a currency (e.g., 'in USD', 'salary in INR'); leave currency=null otherwise."
)

_CLARIFY_SYSTEM_PROMPT = (
    "You update a job-market search request after receiving user clarification answers. "
    "Extract and refine role, location, seniority, work_mode, currency, and default_country using the original request, "
    "the questions asked, and all user answers so far.\n"
    "- The user's latest answer ALWAYS wins for role, location, seniority, work_mode, currency, and default_country.\n"
    "- Keep location strictly as a geographic place (city, metro, state, or country). "
    "NEVER put work-mode words (remote, hybrid, onsite) into location; put them in work_mode (lowercase) instead. "
    "For example, 'mumbai, remote' -> location='Mumbai', work_mode='remote'.\n"
    "- Set currency and currency_explicit=True ONLY when the user explicitly states or asks for a currency "
    "(e.g., 'in USD', 'salary in INR', or naming 'USD'/'INR'/'GBP'/'EUR'). Leave currency=null if not explicitly stated.\n"
    "- Set default_country and country_explicit=True ONLY when the user explicitly states a country preference.\n"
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
    "Toronto/Canada -> 'ca'; Sydney/Australia -> 'au'). If preferred default_country is provided and location is "
    "non-country-specific (or default_country source is 'user'), use that country code.\n"
    "- Preserve the full qualified location (for example 'Austin, Texas') verbatim in SearchPlan.location.\n"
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
    f"2. results_per_page is FIXED at {FIXED_RESULTS_PER_PAGE} in code for every page of every variant; "
    "you choose which title_variant (`what`) and which `page` to fetch.\n"
    "3. Only AFTER every title_variant has had page=1, if accumulated postings < target_postings, "
    "fetch consecutive deeper pages (page=2, page=3, ...) of the highest-yield variants.\n"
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


_CURRENCY_MENTION_ALIASES: dict[str, tuple[str, ...]] = {
    "USD": ("usd", "us dollar", "us dollars", "dollar", "dollars", "$"),
    "INR": ("inr", "indian rupee", "indian rupees", "rupee", "rupees", "rs", "₹"),
    "GBP": ("gbp", "pound sterling", "british pound", "pounds", "£"),
    "EUR": ("eur", "euro", "euros", "€"),
    "CAD": ("cad", "canadian dollar", "canadian dollars"),
    "AUD": ("aud", "australian dollar", "australian dollars"),
    "SGD": ("sgd", "singapore dollar", "singapore dollars"),
}

_EXPLICIT_COUNTRY_RE = re.compile(
    r"\b(?:default\s+)?country(?:\s+code)?\s*(?:=|:|is|in|to)?\s*(in|us|usa|gb|uk|ca|au|de|fr|sg|xyz)\b"
    r"|\b(?:prefer(?:red)?\s+country)\s*(?:=|:|is)?\s*(in|us|usa|gb|uk|ca|au|de|fr|sg)\b",
    re.IGNORECASE,
)

_FALLBACK_CURRENCY_RE = re.compile(
    r"(?:,?\s*(?:with\s+)?(?:salary|salaries|pay|report(?:ed)?)?\s+in\s+(USD|INR|GBP|EUR|CAD|AUD|SGD|XYZ))\b"
    r"|(?:,?\s*currency\s*(?:=|:|is)?\s*(USD|INR|GBP|EUR|CAD|AUD|SGD|XYZ))\b",
    re.IGNORECASE,
)


def _text_explicitly_mentions_currency(text: str, currency: str | None) -> bool:
    """Return True only when `text` explicitly names or asks for a salary currency."""
    norm = normalize_currency(currency)
    if not norm or not text:
        return False
    if re.search(rf"\b{re.escape(norm)}\b", text, re.IGNORECASE):
        return True
    for alias in _CURRENCY_MENTION_ALIASES.get(norm, ()):
        if len(alias) == 1 and alias in {"$","₹","£","€"}:
            if alias in text:
                return True
        elif re.search(rf"\b{re.escape(alias)}\b", text, re.IGNORECASE):
            return True
    return False


def _text_explicitly_mentions_country(text: str, country_code: str | None) -> bool:
    """Return True only when `text` explicitly states a country/default-country preference."""
    norm = normalize_country(country_code)
    if not norm or not text:
        return False
    for match in _EXPLICIT_COUNTRY_RE.finditer(text):
        tok = next((g for g in match.groups() if g), "")
        cand = "us" if tok.lower() == "usa" else normalize_country(tok)
        if cand == norm:
            return True
    return False


def _fallback_comma_parse(raw: str) -> IntakeParse:
    """Split raw 'role, location' on the first comma when LLM intake parsing fails."""
    text = raw.strip()
    currency: str | None = None
    currency_explicit = False
    default_country: str | None = None
    country_explicit = False

    cur_match = _FALLBACK_CURRENCY_RE.search(text)
    if cur_match:
        tok = next((g for g in cur_match.groups() if g), "")
        currency = normalize_currency(tok)
        currency_explicit = currency is not None
        text = (text[: cur_match.start()] + " " + text[cur_match.end() :]).strip(" ,")

    ctry_match = _EXPLICIT_COUNTRY_RE.search(text)
    if ctry_match:
        tok = next((g for g in ctry_match.groups() if g), "")
        cand = "us" if tok.lower() == "usa" else tok
        default_country = normalize_country(cand)
        country_explicit = default_country is not None
        text = (text[: ctry_match.start()] + " " + text[ctry_match.end() :]).strip(" ,")

    if "," in text:
        role_part, location_part = text.split(",", 1)
        role = role_part.strip() or None
        location = location_part.strip() or None
    else:
        role = text or None
        location = None
    return IntakeParse(
        role=role,
        location=location,
        currency=currency,
        currency_explicit=currency_explicit,
        default_country=default_country,
        country_explicit=country_explicit,
    )


def intake(state: ScoutState) -> dict:
    """Parse raw request into structured fields via LLM with comma-split fallback."""
    raw = state.get("request_raw", "").strip()
    notes: list[str] = []
    mem_enabled = (
        bool(state["memory_enabled"])
        if "memory_enabled" in state and state["memory_enabled"] is not None
        else is_memory_enabled()
    )
    user_id = str(state.get("user_id") or DEFAULT_USER_ID).strip() or DEFAULT_USER_ID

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

    currency_val = normalize_currency(parsed.currency)
    currency_src: str | None = state.get("currency_source")
    if currency_val is not None:
        if _text_explicitly_mentions_currency(raw, currency_val):
            currency_src = "user"
        else:
            currency_src = "inferred"
    elif "currency" in state and state.get("currency") is not None:
        currency_val = normalize_currency(state.get("currency"))
    else:
        currency_val = None
        currency_src = None

    country_val = normalize_country(parsed.default_country)
    country_src: str | None = state.get("country_source")
    if country_val is not None:
        if _text_explicitly_mentions_country(raw, country_val):
            country_src = "user"
        else:
            country_src = "inferred"
    elif "default_country" in state and state.get("default_country") is not None:
        country_val = normalize_country(state.get("default_country"))
    else:
        country_val = None
        country_src = None

    notes.append(
        f"intake: parsed role={parsed.role!r}, location={parsed.location!r}, "
        f"seniority={parsed.seniority!r}, work_mode={parsed.work_mode!r}, currency={currency_val!r}"
    )

    updates: dict[str, Any] = {
        "role": parsed.role,
        "location": parsed.location,
        "retry_count": state.get("retry_count", 0),
        "clarification_round": state.get("clarification_round", 0),
        "memory_enabled": mem_enabled,
        "user_id": user_id,
        "run_notes": notes,
    }
    if parsed.seniority is not None:
        updates["seniority"] = parsed.seniority
    if parsed.work_mode is not None:
        updates["work_mode"] = parsed.work_mode
    updates["currency"] = currency_val
    updates["currency_source"] = currency_src
    updates["default_country"] = country_val
    updates["country_source"] = country_src
    return updates


def load_preferences(state: ScoutState, *, store: BaseStore = None) -> dict:
    """Apply remembered currency/default_country from LangGraph Store when not explicitly set."""
    mem_enabled = (
        bool(state["memory_enabled"])
        if "memory_enabled" in state and state["memory_enabled"] is not None
        else is_memory_enabled()
    )
    if not mem_enabled or store is None:
        return {
            "memory_enabled": False,
            "run_notes": ["load_preferences: skipped (memory disabled)"],
        }

    user_id = str(state.get("user_id") or DEFAULT_USER_ID).strip() or DEFAULT_USER_ID
    notes: list[str] = []
    warn = consume_snapshot_warning()
    if warn:
        notes.append(f"load_preferences: {warn}")

    prefs = load_preferences_from_store(store, user_id=user_id)
    updates: dict[str, Any] = {"memory_enabled": True}

    if "currency" in prefs and state.get("currency_source") != "user":
        updates["currency"] = prefs["currency"]
        updates["currency_source"] = "memory"
        notes.append(f"applied remembered preference: currency={prefs['currency']}")

    if "default_country" in prefs and state.get("country_source") != "user":
        updates["default_country"] = prefs["default_country"]
        updates["country_source"] = "memory"
        notes.append(f"applied remembered preference: default_country={prefs['default_country']}")

    if not notes:
        notes.append("load_preferences: no remembered preferences applied")
    updates["run_notes"] = notes
    return updates


def assess_clarity(state: ScoutState) -> dict:
    """Assess role and location specificity via LLM structured output with heuristic fallback."""
    role = state.get("role")
    location = state.get("location")
    raw_request = state.get("request_raw", "")
    notes: list[str] = []

    try:
        structured_llm = get_llm().with_structured_output(ClarityAssessment)
        prompt = (
            f"Raw request: {raw_request!r}\n"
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
        "asked_questions": [],
        "run_notes": notes,
    }
    if assessment.seniority is not None:
        updates["seniority"] = assessment.seniority
    if assessment.work_mode is not None:
        updates["work_mode"] = assessment.work_mode

    cand_cur = normalize_currency(assessment.currency)
    if cand_cur is not None:
        if _text_explicitly_mentions_currency(raw_request, cand_cur):
            updates["currency"] = cand_cur
            updates["currency_source"] = "user"
        elif state.get("currency_source") not in {"user", "memory"}:
            updates["currency"] = cand_cur
            updates["currency_source"] = "inferred"

    cand_ctry = normalize_country(assessment.default_country)
    if cand_ctry is not None:
        if _text_explicitly_mentions_country(raw_request, cand_ctry):
            updates["default_country"] = cand_ctry
            updates["country_source"] = "user"
        elif state.get("country_source") not in {"user", "memory"}:
            updates["default_country"] = cand_ctry
            updates["country_source"] = "inferred"
    return updates


_ABBREV_PLACE_TOKENS: frozenset[str] = frozenset(
    {"tx", "ny", "ca", "wa", "il", "ma", "uk", "us", "usa", "uae", "ncr", "dc"}
)

_KNOWN_STATES_REGIONS: frozenset[str] = _US_STATE_NAMES | frozenset(
    {
        "maharashtra",
        "karnataka",
        "telangana",
        "tamil nadu",
        "west bengal",
        "uttar pradesh",
        "haryana",
        "gujarat",
        "rajasthan",
        "kerala",
        "delhi ncr",
        "ontario",
        "quebec",
        "british columbia",
        "england",
        "scotland",
        "wales",
        "new south wales",
        "victoria",
        "queensland",
    }
)


def _title_case_place(place: str) -> str:
    """Title-case geographic place names while keeping uppercase short abbreviations."""
    parts: list[str] = []
    for seg in place.split(","):
        words = [
            w.upper() if w.lower() in _ABBREV_PLACE_TOKENS and w.isupper() else w.title()
            for w in seg.strip().split()
        ]
        if words:
            parts.append(" ".join(words))
    return ", ".join(parts)


def _qualify_location_with_region(
    updated_location: str | None,
    original_location: str | None,
    *,
    has_conflict: bool,
) -> str | None:
    """Qualify a city answer with its original state/region when consistent (e.g., Austin -> Austin, Texas)."""
    if not updated_location:
        return None
    cand = updated_location.strip()
    if has_conflict or not original_location:
        return cand

    orig = original_location.strip()
    orig_norm = orig.lower()
    if orig_norm not in _KNOWN_STATES_REGIONS:
        return cand

    if cand.lower() == orig_norm:
        return _title_case_place(cand)

    if "," in cand and orig_norm in cand.lower():
        return _title_case_place(cand)

    if "," not in cand and orig_norm not in cand.lower():
        mapped_region = _CITY_TO_REGION.get(cand.lower())
        if mapped_region is None or mapped_region.lower() == orig_norm:
            return f"{_title_case_place(cand)}, {_title_case_place(orig)}"

    return cand


def clarify(state: ScoutState) -> dict:
    """Pause via interrupt() for user answers, then update search fields via LLM."""
    # Keep everything before interrupt() pure and side-effect free because LangGraph
    # re-executes the node from the top when Command(resume=...) is invoked.
    questions = list(state.get("clarification_questions") or [])
    raw_answers = interrupt({"kind": "clarification", "questions": questions})

    new_answers = _normalize_answers(raw_answers)
    existing_answers = list(state.get("clarification_answers") or [])
    all_answers = existing_answers + new_answers
    asked_questions = list(state.get("asked_questions") or []) + questions
    next_round = state.get("clarification_round", 0) + 1

    role = state.get("role")
    location = state.get("location")
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    currency = state.get("currency")
    currency_source = state.get("currency_source")
    default_country = state.get("default_country")
    country_source = state.get("country_source")
    notes: list[str] = [
        f"clarify (round {next_round}): received {len(new_answers)} answer(s)"
    ]

    try:
        structured_llm = get_llm().with_structured_output(ClarityAssessment)
        prompt = (
            f"Original request: {state.get('request_raw', '')!r}\n"
            f"Current fields: role={role!r}, location={location!r}, "
            f"seniority={seniority!r}, work_mode={work_mode!r}, currency={currency!r}, "
            f"default_country={default_country!r}\n"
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
    has_conflict = bool(assessment.has_conflict or assessment.conflicts)
    updated_location = _qualify_location_with_region(
        assessment.location or location,
        location,
        has_conflict=has_conflict,
    )
    updated_seniority = assessment.seniority if assessment.seniority is not None else seniority
    updated_work_mode = assessment.work_mode if assessment.work_mode is not None else work_mode

    new_answers_text = " ".join(new_answers)
    all_user_text = f"{state.get('request_raw', '')} {' '.join(all_answers)}"
    cand_cur = normalize_currency(assessment.currency)
    updated_currency = currency
    updated_currency_source = currency_source
    if cand_cur is not None:
        ans_explicit = _text_explicitly_mentions_currency(new_answers_text, cand_cur) or (
            assessment.currency_explicit and _text_explicitly_mentions_currency(all_user_text, cand_cur)
        )
        if ans_explicit:
            updated_currency = cand_cur
            updated_currency_source = "user"
        elif currency_source not in {"user", "memory"}:
            updated_currency = cand_cur
            updated_currency_source = "inferred"

    cand_ctry = normalize_country(assessment.default_country)
    updated_country = default_country
    updated_country_source = country_source
    if cand_ctry is not None:
        ans_ctry_explicit = _text_explicitly_mentions_country(new_answers_text, cand_ctry) or (
            assessment.country_explicit and _text_explicitly_mentions_country(all_user_text, cand_ctry)
        )
        if ans_ctry_explicit:
            updated_country = cand_ctry
            updated_country_source = "user"
        elif country_source not in {"user", "memory"}:
            updated_country = cand_ctry
            updated_country_source = "inferred"

    if has_conflict:
        conflict_detail = "; ".join(assessment.conflicts) if assessment.conflicts else "answer contradicted original request"
        notes.append(
            f"clarify conflict detected: {conflict_detail} "
            f"(original role={role!r}, original location={location!r}; "
            f"answers={new_answers!r}; used role={updated_role!r}, location={updated_location!r})"
        )
    notes.append(f"clarify resolved: role={updated_role!r}, location={updated_location!r}")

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
            if updated_currency is None and assumed_fields["currency"] is not None:
                updated_currency = assumed_fields["currency"]
                updated_currency_source = "inferred"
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
        "currency_source": updated_currency_source,
        "default_country": updated_country,
        "country_source": updated_country_source,
        "clarification_answers": all_answers,
        "clarification_questions": next_questions,
        "asked_questions": asked_questions,
        "clarification_round": next_round,
        "run_notes": notes,
    }


def save_preferences(state: ScoutState, *, store: BaseStore = None) -> dict:
    """Persist explicit user-stated currency/default_country into LangGraph Store."""
    mem_enabled = (
        bool(state["memory_enabled"])
        if "memory_enabled" in state and state["memory_enabled"] is not None
        else is_memory_enabled()
    )
    if not mem_enabled or store is None:
        return {"run_notes": ["save_preferences: skipped (memory disabled)"]}

    user_id = str(state.get("user_id") or DEFAULT_USER_ID).strip() or DEFAULT_USER_ID
    cur_to_save = state.get("currency") if state.get("currency_source") == "user" else None
    ctry_to_save = state.get("default_country") if state.get("country_source") == "user" else None
    if not cur_to_save and not ctry_to_save:
        return {"run_notes": ["save_preferences: no explicit user preferences to save"]}

    saved = save_preferences_to_store(
        store,
        user_id=user_id,
        currency=cur_to_save,
        default_country=ctry_to_save,
    )
    if not saved:
        return {"run_notes": ["save_preferences: no valid explicit user preferences to save"]}
    parts = ", ".join(f"{k}={v}" for k, v in saved.items())
    return {"run_notes": [f"save_preferences: saved {parts}"]}


_IN_LOCATIONS = frozenset(
    {"india", "bangalore", "bengaluru", "pune", "mumbai", "hyderabad", "delhi", "chennai", "noida", "gurgaon"}
)
_GB_LOCATIONS = frozenset({"uk", "united kingdom", "london", "manchester", "birmingham", "edinburgh"})
_US_HINTS = _US_STATE_NAMES | frozenset(
    {"usa", "us", "united states", "austin", "dallas", "houston", "san francisco", "new york", "seattle", "boston", "chicago"}
)


def _location_has_country_hint(location: str | None) -> bool:
    loc = (location or "").lower()
    return any(token in loc for token in (_IN_LOCATIONS | _GB_LOCATIONS | _US_HINTS))


def _infer_country_code(
    location: str | None,
    *,
    default_country: str | None = None,
    country_source: str | None = None,
) -> str:
    """Infer Adzuna country code, honoring explicit or remembered default_country appropriately."""
    if country_source == "user" and default_country:
        return str(default_country).strip().lower()
    loc = (location or "").lower()
    if any(token in loc for token in _IN_LOCATIONS):
        return "in"
    if any(token in loc for token in _GB_LOCATIONS):
        return "gb"
    if any(token in loc for token in _US_HINTS):
        return "us"
    if default_country:
        return str(default_country).strip().lower()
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


def _deterministic_role_variants(role: str | None) -> list[str]:
    """Generate clean, same-family deterministic title variants for fallback or padding."""
    base = (role or "Software Engineer").strip()
    lower = base.lower()
    candidates: list[str] = [base]
    if re.search(r"\bengineers?\b", lower):
        swapped = re.sub(r"\bengineers?\b", "Developer", base, flags=re.IGNORECASE)
        candidates.append(swapped)
        if "software" in lower:
            candidates.extend(["Backend Engineer", "Full Stack Developer"])
        else:
            candidates.extend([f"Senior {base}", f"Lead {base}"])
    elif re.search(r"\bdevelopers?\b", lower):
        swapped = re.sub(r"\bdevelopers?\b", "Engineer", base, flags=re.IGNORECASE)
        candidates.extend([swapped, f"Senior {base}", f"Lead {base}"])
    elif re.search(r"\banalysts?\b", lower):
        candidates.extend([f"Senior {base}", "BI Analyst", f"Business {base}"])
    else:
        candidates.extend([f"Senior {base}", f"Lead {base}", f"{base} Associate"])

    kept, _ = filter_title_variants(candidates, role)
    return kept or [base]


def _fallback_search_plan(state: ScoutState) -> SearchPlan:
    """Build a deterministic SearchPlan when LLM planning is unavailable."""
    role = (state.get("role") or "Software Engineer").strip()
    location = (state.get("location") or "Bangalore").strip()
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    country = _infer_country_code(
        location,
        default_country=state.get("default_country"),
        country_source=state.get("country_source"),
    )

    base_variants = _deterministic_role_variants(role)[:3]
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
            f"Preferred default_country: {state.get('default_country')!r} "
            f"(source={state.get('country_source')!r})\n"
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

    # Post-validate LLM variants: drop excluded disciplines or unrelated role families.
    kept_variants, dropped_variants = filter_title_variants(plan.title_variants, role)
    if dropped_variants:
        notes.append(
            f"plan_search: dropped excluded/off-role title_variants {dropped_variants!r} for role={role!r}"
        )
    plan.title_variants = kept_variants

    # Seniority and work_mode have no Adzuna API filter; ensure variants include those keywords.
    plan.title_variants = _inject_keyword_variants(
        plan.title_variants or ([role.strip()] if role and role.strip() else ["Software Engineer"]),
        plan.seniority or seniority,
        plan.work_mode or work_mode,
    )
    if len(plan.title_variants) < 3:
        seen_lower = {v.lower() for v in plan.title_variants}
        for extra in _deterministic_role_variants(role):
            if len(plan.title_variants) >= 3:
                break
            if extra.lower() not in seen_lower:
                plan.title_variants.append(extra)
                seen_lower.add(extra.lower())

    # Keep qualified '<City>, <State>' location from state if planner dropped the state qualifier.
    if location and (
        not plan.location
        or ("," in location and "," not in plan.location)
        or plan.location.strip().lower() == location.split(",", 1)[0].strip().lower()
    ):
        plan.location = location.strip()

    if state.get("country_source") == "user" and state.get("default_country"):
        plan.country = str(state["default_country"]).strip().lower()
    elif (
        state.get("country_source") == "memory"
        and state.get("default_country")
        and not _location_has_country_hint(location)
    ):
        plan.country = str(state["default_country"]).strip().lower()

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


def approve_plan(state: ScoutState) -> dict:
    """Optionally pause via interrupt() so the user can approve or edit SearchPlan once."""
    # Keep everything before interrupt() pure and side-effect free (no LLM calls or writes),
    # because LangGraph re-executes this node from the top on Command(resume=...).
    current_plan = dict(state.get("search_plan") or {})
    decision = interrupt({"kind": "plan_approval", "plan": current_plan})

    if not isinstance(decision, dict):
        return {
            "run_notes": [
                f"approve_plan: rejected malformed resume payload ({type(decision).__name__}); continuing with original plan"
            ]
        }

    action = str(decision.get("action") or "").strip().lower()
    if action == "approve":
        return {"run_notes": ["approve_plan: plan approved by user"]}
    if action != "edit":
        return {
            "run_notes": [
                f"approve_plan: rejected unknown action {action!r}; continuing with original plan"
            ]
        }

    notes: list[str] = []
    candidate = dict(current_plan)
    role = state.get("role")

    if "title_variants" in decision and decision["title_variants"] is not None:
        raw_variants = decision["title_variants"]
        if not isinstance(raw_variants, list):
            return {
                "run_notes": [
                    "approve_plan: rejected malformed title_variants (expected list); continuing with original plan"
                ]
            }
        cleaned_variants: list[str] = []
        seen_lower: set[str] = set()
        for item in raw_variants:
            if not isinstance(item, str):
                return {
                    "run_notes": [
                        "approve_plan: rejected non-string entry in title_variants; continuing with original plan"
                    ]
                }
            trimmed = item.strip()[:80]
            if not trimmed or trimmed.lower() in seen_lower:
                continue
            seen_lower.add(trimmed.lower())
            cleaned_variants.append(trimmed)
        cleaned_variants = cleaned_variants[:6]
        if not cleaned_variants:
            return {
                "run_notes": [
                    "approve_plan: rejected empty title_variants edit; continuing with original plan"
                ]
            }
        kept_variants, dropped_variants = filter_title_variants(cleaned_variants, role)
        if dropped_variants:
            notes.append(
                f"approve_plan: dropped off-role variant(s) {dropped_variants!r} for role={role!r}"
            )
        if not kept_variants:
            notes.append(
                "approve_plan: rejected edit because all edited variants were off-role; continuing with original plan"
            )
            return {"run_notes": notes}
        candidate["title_variants"] = kept_variants[:6]

    if "location" in decision and decision["location"] is not None:
        raw_loc = decision["location"]
        if not isinstance(raw_loc, str):
            notes.append(
                "approve_plan: rejected non-string location; continuing with original plan"
            )
            return {"run_notes": notes}
        cleaned_loc = raw_loc.strip()[:120]
        if not cleaned_loc:
            notes.append(
                "approve_plan: rejected empty location edit; continuing with original plan"
            )
            return {"run_notes": notes}
        candidate["location"] = cleaned_loc

    if "max_days_old" in decision and decision["max_days_old"] is not None:
        raw_days = decision["max_days_old"]
        if isinstance(raw_days, bool) or not isinstance(raw_days, int):
            try:
                if isinstance(raw_days, bool):
                    raise ValueError("bool is not valid int")
                raw_days = int(str(raw_days).strip())
            except (TypeError, ValueError):
                notes.append(
                    f"approve_plan: rejected invalid max_days_old {raw_days!r}; continuing with original plan"
                )
                return {"run_notes": notes}
        candidate["max_days_old"] = max(1, min(90, raw_days))

    if "target_postings" in decision and decision["target_postings"] is not None:
        raw_target = decision["target_postings"]
        if isinstance(raw_target, bool) or not isinstance(raw_target, int):
            try:
                if isinstance(raw_target, bool):
                    raise ValueError("bool is not valid int")
                raw_target = int(str(raw_target).strip())
            except (TypeError, ValueError):
                notes.append(
                    f"approve_plan: rejected invalid target_postings {raw_target!r}; continuing with original plan"
                )
                return {"run_notes": notes}
        candidate["target_postings"] = max(10, min(200, raw_target))

    try:
        validated = SearchPlan.model_validate(candidate)
    except Exception as exc:
        notes.append(
            f"approve_plan: rejected malformed edit ({type(exc).__name__}); continuing with original plan"
        )
        return {"run_notes": notes}

    new_plan = validated.model_dump()
    changes: list[str] = []
    for field in ("title_variants", "location", "max_days_old", "target_postings"):
        old_val = current_plan.get(field)
        new_val = new_plan.get(field)
        if new_val != old_val:
            changes.append(f"{field}: {old_val!r} -> {new_val!r}")

    if changes:
        notes.append(f"approve_plan: plan edited by user: {'; '.join(changes)}")
    else:
        notes.append("approve_plan: plan approved by user")

    return {
        "search_plan": new_plan,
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

    expected_keys = {v.lower(): v for v in variants}
    queried_variants: set[str] = set()
    variant_page_size: dict[str, int] = {}
    variant_max_page: dict[str, int] = {}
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
                        "fixed_results_per_page": FIXED_RESULTS_PER_PAGE,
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
            if result.get("cached"):
                notes.append(
                    f"{note_prefix} [CACHED fetched_at={result.get('fetched_at')}]: "
                    f"search_jobs(what={what!r}, where={call_where!r}, country={call_country!r}, "
                    f"page={page}, results_per_page={args['results_per_page']}) "
                    f"-> returned {len(new_batch)}/{total_avail} (served from cache, not fresh)"
                )
            else:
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
                req_key = req_what.lower()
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

                # Keep page numbering consecutive per variant so changing page sizes/gaps cannot skip items.
                last_page = variant_max_page.get(req_key, 0)
                if req_page > last_page + 1:
                    req_page = last_page + 1

                # Enforce fixed, reproducible page size (25) for every page of every variant.
                if req_key not in variant_page_size:
                    variant_page_size[req_key] = FIXED_RESULTS_PER_PAGE
                enforced_rpp = variant_page_size[req_key]
                variant_max_page[req_key] = max(last_page, req_page)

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
                rpp=FIXED_RESULTS_PER_PAGE,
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
                    rpp=FIXED_RESULTS_PER_PAGE,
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
    """Normalize, deduplicate, and filter accumulated postings via pure-Python cleaning."""
    raw_postings = list(state.get("postings") or [])
    plan = dict(state.get("search_plan") or {})
    role = state.get("role")
    retry_count = state.get("retry_count", 0)

    relevant_postings, stats = clean_postings(raw_postings, plan, role=role)
    rejected_samples = sample_rejected_titles(raw_postings, plan, role=role, limit=10)
    partial_overlap_rejected = sample_rejected_titles(
        raw_postings, plan, role=role, limit=15, require_role_overlap=True
    )
    relevant_count = stats["relevant_count"]

    data_limited = False
    dataset_notes: list[str] = []
    if relevant_count < MIN_POSTINGS and retry_count >= 2:
        data_limited = True
        if relevant_count == 0:
            dataset_notes.append(
                "No relevant postings found after 2 broadening attempts: results are directional with no market data."
            )
        else:
            dataset_notes.append(
                f"Only {relevant_count} relevant postings found after 2 broadening attempts: results are directional."
            )

    notes = [
        "clean_dedupe: "
        f"fetched={stats['fetched_count']}, unique={stats['unique_count']}, "
        f"relevant={stats['relevant_count']}, duplicates_removed={stats['duplicates_removed']}, "
        f"irrelevant_removed={stats['irrelevant_removed']}, missing_title={stats['missing_title']}, "
        f"missing_company={stats['missing_company']}, missing_date={stats['missing_date']}"
    ]
    if partial_overlap_rejected:
        notes.append(
            f"clean_dedupe partial-overlap rejected titles (up to 15): {partial_overlap_rejected!r}"
        )
    if rejected_samples:
        notes.append(f"clean_dedupe rejected samples (up to 10): {rejected_samples!r}")
    if dataset_notes:
        notes.extend(f"clean_dedupe caveat: {note}" for note in dataset_notes)

    return {
        "postings": relevant_postings,
        "fetched_count": stats["fetched_count"],
        "unique_count": stats["unique_count"],
        "relevant_count": relevant_count,
        "data_limited": data_limited,
        "dataset_notes": dataset_notes,
        "run_notes": notes,
    }


_DROP_MODIFIERS: frozenset[str] = frozenset(
    {
        "senior",
        "sr",
        "junior",
        "jr",
        "lead",
        "staff",
        "principal",
        "mid",
        "entry",
        "associate",
        "remote",
        "hybrid",
        "onsite",
        "on-site",
        "wfh",
    }
)

_CITY_TO_REGION: dict[str, str] = {
    "pune": "Maharashtra",
    "mumbai": "Maharashtra",
    "bangalore": "Karnataka",
    "bengaluru": "Karnataka",
    "hyderabad": "Telangana",
    "chennai": "Tamil Nadu",
    "kolkata": "West Bengal",
    "delhi": "Delhi NCR",
    "new delhi": "Delhi NCR",
    "noida": "Uttar Pradesh",
    "gurgaon": "Haryana",
    "gurugram": "Haryana",
    "austin": "Texas",
    "dallas": "Texas",
    "houston": "Texas",
    "san francisco": "California",
    "los angeles": "California",
    "seattle": "Washington",
    "new york": "New York",
    "boston": "Massachusetts",
    "chicago": "Illinois",
    "london": "United Kingdom",
    "manchester": "United Kingdom",
}

_COUNTRY_NAMES: dict[str, str] = {
    "in": "India",
    "us": "United States",
    "gb": "United Kingdom",
    "ca": "Canada",
    "au": "Australia",
    "de": "Germany",
    "fr": "France",
    "sg": "Singapore",
}


def _strip_modifiers(text: str, extra_words: set[str]) -> str:
    tokens = [
        tok
        for tok in text.split()
        if tok.lower().strip(",/-") not in _DROP_MODIFIERS
        and tok.lower().strip(",/-") not in extra_words
    ]
    return re.sub(r"\s+", " ", " ".join(tokens)).strip()


def _broaden_variants_round_1(
    variants: list[str],
    role: str | None,
    seniority: str | None,
    work_mode: str | None,
) -> list[str]:
    extra: set[str] = set()
    for val in (seniority, work_mode):
        if val:
            extra.update(w.lower() for w in val.split())

    broadened: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        cleaned = candidate.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            broadened.append(cleaned)

    for variant in variants:
        _add(_strip_modifiers(variant, extra))

    base_role = _strip_modifiers(role or "", extra) or (broadened[0] if broadened else "")
    if base_role:
        _add(base_role)
        words = base_role.split()
        if len(words) >= 3:
            _add(" ".join(words[1:]))
            _add(f"{words[0]} {words[-1]}")
            _add(words[-1])
        elif len(words) == 2:
            _add(f"{words[0]} Specialist")
            _add(words[-1])

    return broadened[:5]


def _broaden_location_round_2(location: str, country: str) -> str:
    loc = location.strip()
    if "," in loc:
        broader = loc.split(",", 1)[1].strip()
        if broader and broader.lower() != loc.lower():
            return broader
    mapped = _CITY_TO_REGION.get(loc.lower())
    if mapped and mapped.lower() != loc.lower():
        return mapped
    nationwide = _COUNTRY_NAMES.get(country.lower(), country.upper())
    return nationwide if nationwide.lower() != loc.lower() else loc


def broaden_search(state: ScoutState) -> dict:
    """Deterministically widen SearchPlan for round 1 (variants/age) and round 2 (location/age)."""
    next_retry = state.get("retry_count", 0) + 1
    plan = dict(state.get("search_plan") or {})
    old_variants = list(plan.get("title_variants") or [])
    old_days = int(plan.get("max_days_old") or 30)
    old_location = str(plan.get("location") or state.get("location") or "")
    country = str(plan.get("country") or _infer_country_code(old_location))

    plan["broadening_level"] = next_retry
    changes: list[str] = [f"broadening_level={next_retry}"]

    if next_retry == 1:
        new_variants = _broaden_variants_round_1(
            old_variants,
            state.get("role"),
            plan.get("seniority") or state.get("seniority"),
            plan.get("work_mode") or state.get("work_mode"),
        )
        plan["title_variants"] = new_variants
        plan["seniority"] = None
        plan["work_mode"] = None
        plan["max_days_old"] = max(old_days, 60)
        changes.append("dropped seniority/work_mode from title_variants and added generic variants")
        changes.append(f"title_variants: {old_variants!r} -> {new_variants!r}")
        changes.append(f"max_days_old: {old_days} -> {plan['max_days_old']}")
    else:
        new_location = _broaden_location_round_2(old_location, country)
        plan["location"] = new_location
        plan["max_days_old"] = max(old_days, 90)
        changes.append(f"location: {old_location!r} -> {new_location!r}")
        changes.append(f"max_days_old: {old_days} -> {plan['max_days_old']}")

    return {
        "retry_count": next_retry,
        "search_plan": plan,
        "run_notes": [f"broaden_search (round {next_retry}): " + "; ".join(changes)],
    }


def extract_batch(state: dict[str, Any]) -> dict[str, Any]:
    """Run hybrid skill extraction for one Send fan-out batch (with retry + keyword fallback)."""
    batch_index = int(state.get("batch_index", 0))
    batch_postings = list(state.get("batch_postings") or [])

    try:
        extracted, notes = extract_skills_batch(batch_postings)
    except Exception as exc:
        extracted = {}
        for idx, posting in enumerate(batch_postings):
            pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
            title = str(posting.get("title") or "")
            raw_obj = posting.get("raw") if isinstance(posting.get("raw"), dict) else {}
            desc_raw = str(posting.get("description") or raw_obj.get("description") or "")
            extracted[pid] = extract_skills_keywords(title, desc_raw)
        notes = [
            f"skill_analysis: unexpected batch error ({type(exc).__name__}); "
            "used deterministic keyword fallback"
        ]

    postings_out: list[dict[str, Any]] = []
    for idx, posting in enumerate(batch_postings):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
        postings_out.append(
            {
                "posting_id": pid,
                "skills": sorted(extracted.get(pid, set())),
            }
        )

    return {
        "batch_skill_results": [
            {
                "batch_index": batch_index,
                "postings": postings_out,
                "notes": list(notes),
            }
        ]
    }


def analyse(state: ScoutState) -> dict:
    """Run demand, salary, and batched (sequential or Send-reduced) skill analysis."""
    postings = list(state.get("postings") or [])
    batch_results = list(state.get("batch_skill_results") or [])
    plan = dict(state.get("search_plan") or {})
    country = str(
        plan.get("country")
        or _infer_country_code(
            state.get("location"),
            default_country=state.get("default_country"),
            country_source=state.get("country_source"),
        )
    )
    currency_source = state.get("currency_source")
    requested_currency = None if currency_source == "inferred" else state.get("currency")
    data_limited = bool(state.get("data_limited", False))
    dataset_notes = list(state.get("dataset_notes") or [])

    if not postings:
        demand = analyze_demand([])
        compensation = analyze_salaries([], country=country, requested_currency=requested_currency)
        skills = analyze_skills([])
        assumptions = list(compensation.get("assumptions") or [])
        analysis_notes = ["No relevant postings available for market analysis."]
        analysis = {
            "demand": demand,
            "compensation": compensation,
            "skills": skills,
            "batches": 0,
            "assumptions": assumptions,
            "notes": analysis_notes,
            "data_limited": data_limited,
            "dataset_notes": dataset_notes,
        }
        out: dict[str, Any] = {
            "analysis": analysis,
            "run_notes": ["analyse: 0 postings to analyze (batches=0, data_limited=True)"],
        }
        if batch_results:
            out["batch_skill_results"] = Overwrite([])
        return out

    demand = analyze_demand(postings)
    compensation = analyze_salaries(postings, country=country, requested_currency=requested_currency)
    used_send_parallel = bool(batch_results)
    if used_send_parallel:
        skills = merge_batch_skill_results(postings, batch_results)
    else:
        skills = analyze_skills(postings)

    assumptions = list(compensation.get("assumptions") or [])
    analysis_notes = list(skills.get("notes") or [])
    batches_count = int(skills.get("batches") or 0)

    analysis = {
        "demand": demand,
        "compensation": compensation,
        "skills": skills,
        "batches": batches_count,
        "assumptions": assumptions,
        "notes": analysis_notes,
        "data_limited": data_limited,
        "dataset_notes": dataset_notes,
    }

    run_notes = [
        f"analyse: analysed {len(postings)} posting(s) across {batches_count} skill batch(es), "
        f"n_disclosed={compensation['n_disclosed']}, unique_skills={len(skills.get('skills', []))}, "
        f"data_limited={data_limited}"
    ]
    if used_send_parallel:
        run_notes.append(f"analyse: skills extracted in {batches_count} parallel batches (Send API)")
    run_notes.extend(f"analyse skill note: {n}" for n in analysis_notes)

    result: dict[str, Any] = {
        "analysis": analysis,
        "run_notes": run_notes,
    }
    if used_send_parallel:
        result["batch_skill_results"] = Overwrite([])
    return result


_BRIEF_SYSTEM_PROMPT = (
    "You write concise, executive-ready phrasing for a talent market brief using ONLY the supplied facts.\n"
    "Rules:\n"
    "- summary MUST be exactly 2 to 3 clear sentences grounded strictly in the provided facts.\n"
    "- Do NOT use the word 'active' to describe postings; say 'advertised' instead.\n"
    "- If data_limited is True or postings_analysed is 0, state that plainly in summary.\n"
    "- When compensation_confidence is 'Low', summary MUST NOT state the salary median, Q1, Q3, "
    "or monetary figures as a headline; if mentioning pay in summary, write it ONLY as "
    "'only <n_disclosed> of <postings_analysed> postings disclose pay'.\n"
    "- Match intensity to outlook_rating: do NOT use intensity adverbs ('highly', 'extremely', 'very', 'intensely') "
    "in summary unless outlook_rating is 'Hard to fill'.\n"
    "- insight_texts MUST have the exact same length and order as insight_candidates.\n"
    "- NEVER invent, round differently, or alter any number; every numeric value you write MUST appear "
    "in the supplied facts.\n"
    "- suggested_job_title should be a clean, realistic market job title matching the role."
)

_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _extract_numbers(text: str) -> set[float]:
    values: set[float] = set()
    for tok in _NUMBER_RE.findall(text or ""):
        try:
            values.add(float(tok.replace(",", "")))
        except ValueError:
            continue
    return values


def _build_brief_facts(state: ScoutState) -> dict[str, Any]:
    """Assemble deterministic facts, insight candidates, recommendations, outlook, and run notes."""
    analysis = dict(state.get("analysis") or {})
    demand = dict(analysis.get("demand") or {})
    recency = dict(demand.get("recency") or {})
    comp = dict(analysis.get("compensation") or {})
    skills_data = dict(analysis.get("skills") or {})
    skills_list = list(skills_data.get("skills") or [])

    role = state.get("role") or "Target Role"
    location = state.get("location") or "Target Location"
    relevant_count = int(demand.get("relevant_count") or 0)
    fetched_count = int(state.get("fetched_count") or relevant_count)
    data_limited = bool(state.get("data_limited") or analysis.get("data_limited"))
    dataset_notes = list(state.get("dataset_notes") or analysis.get("dataset_notes") or [])

    # Insight 1: demand volume
    c1, r1 = compute_confidence(
        relevant_count, relevant_count, data_limited=data_limited, consistent_evidence=True
    )
    t1 = (
        f"{relevant_count} relevant {role} postings were identified in {location}."
        if relevant_count > 0
        else f"0 relevant {role} postings were found in {location} after search broadening."
    )

    # Insight 2: recency
    within_14 = int(recency.get("within_14_days") or 0)
    median_age = recency.get("median_age_days")
    c2, r2 = compute_confidence(within_14, relevant_count, data_limited=data_limited)
    if median_age is not None:
        t2 = f"{within_14} of {relevant_count} postings were listed within 14 days (median age {median_age} days)."
    else:
        t2 = f"0 of {relevant_count} postings had valid dates within 14 days."

    # Insight 3: employer breadth
    disclosed_emp_postings = max(0, relevant_count - int(demand.get("missing_company_count") or 0))
    unique_emp = int(demand.get("unique_employer_count") or len(demand.get("top_employers") or []))
    top_employers = list(demand.get("top_employers") or [])
    c3, r3 = compute_confidence(disclosed_emp_postings, relevant_count, data_limited=data_limited)
    if top_employers:
        lead = top_employers[0]
        t3 = (
            f"Demand spans {unique_emp} unique employers, led by {lead['employer']} "
            f"with {lead['count']} postings."
        )
    else:
        t3 = f"0 employers had disclosed company names across {relevant_count} postings."

    # Insight 4: compensation
    n_disclosed = int(comp.get("n_disclosed") or 0)
    currency = str(comp.get("currency") or "INR")
    c4, r4 = compute_confidence(n_disclosed, relevant_count, data_limited=data_limited)
    if n_disclosed > 0:
        t4 = (
            f"Disclosed annual pay spans {n_disclosed} postings ({comp.get('pct_disclosed', 0)}%), "
            f"with median {currency} {comp['median']:,.0f} (Q1 {comp['q1']:,.0f} to Q3 {comp['q3']:,.0f})."
        )
    else:
        t4 = f"0 postings disclosed salary figures in {currency}."

    candidates: list[Insight] = [
        Insight(text=t1, confidence=c1, confidence_reason=r1, n_postings=relevant_count, metric="demand_volume"),
        Insight(text=t2, confidence=c2, confidence_reason=r2, n_postings=within_14, metric="recency_14d"),
        Insight(text=t3, confidence=c3, confidence_reason=r3, n_postings=disclosed_emp_postings, metric="employer_breadth"),
        Insight(text=t4, confidence=c4, confidence_reason=r4, n_postings=n_disclosed, metric="compensation"),
    ]

    # Insight 5: top skills
    skills_conf = "Low"
    if skills_list:
        top_skill = skills_list[0]
        c5, r5 = compute_confidence(int(top_skill["count"]), relevant_count, data_limited=data_limited)
        skills_conf = c5
        top3_str = ", ".join(f"{s['skill']} ({s['count']}, {s['pct']}%)" for s in skills_list[:3])
        t5 = (
            f"Top concrete skills mentioned across {relevant_count} advertised postings: {top3_str}; "
            "percentages reflect the share of postings whose truncated snippet mentions the skill (a lower bound)."
        )
        candidates.append(
            Insight(text=t5, confidence=c5, confidence_reason=r5, n_postings=int(top_skill["count"]), metric="top_skills")
        )

    outlook_dict = compute_hiring_outlook(analysis)
    outlook = HiringOutlook(rating=outlook_dict["rating"], reason=outlook_dict["reason"])

    if n_disclosed > 0:
        band_min = comp.get("q1") if comp.get("q1") is not None else comp.get("min")
        band_max = comp.get("q3") if comp.get("q3") is not None else comp.get("max")
        if n_disclosed < 10:
            basis = (
                f"indicative ({n_disclosed} postings); interquartile range (Q1-Q3) "
                f"from {n_disclosed} disclosed annual postings"
            )
        else:
            basis = f"Interquartile range (Q1-Q3) from {n_disclosed} disclosed annual postings"
    else:
        band_min = None
        band_max = None
        basis = "indicative (0 postings); no disclosed salaries available"

    skills_note = (
        "indicative; lower bound from truncated snippets"
        if skills_list and skills_conf == "Low"
        else None
    )
    recommendations = Recommendations(
        job_title=role,
        salary_band=SalaryBand(
            min=band_min,
            max=band_max,
            currency=currency,
            period="annual",
            basis=basis,
        ),
        top_skills=[s["skill"] for s in skills_list[:5]],
        skills_note=skills_note,
    )

    limitations = list(dataset_notes)
    for note in analysis.get("notes") or []:
        if note not in limitations:
            limitations.append(note)
    hourly_cnt = int(comp.get("converted_hourly_count") or 0)
    monthly_cnt = int(comp.get("converted_monthly_count") or 0)
    implausible_cnt = int(comp.get("excluded_implausible_count") or 0)
    predicted_cnt = int(comp.get("excluded_predicted_count") or 0)
    limitations.append(
        f"Salary normalization: {hourly_cnt} hourly converted, {monthly_cnt} monthly converted, "
        f"{implausible_cnt} implausible excluded, and {predicted_cnt} predicted excluded."
    )
    if outlook_dict.get("limitation") and outlook_dict["limitation"] not in limitations:
        limitations.append(outlook_dict["limitation"])
    if any("served from cache" in n.lower() for n in (state.get("run_notes") or [])):
        limitations.append(
            "One or more Adzuna job search responses were served from local cache rather than freshly fetched."
        )

    prior_failures = [
        n
        for n in (state.get("run_notes") or [])
        if any(tok in n.lower() for tok in ("failed", "fallback", "error", "conflict"))
    ]

    asked_questions = list(
        state.get("asked_questions") or state.get("clarification_questions") or []
    )
    run_notes_model = RunNotes(
        original_request=state.get("request_raw", ""),
        clarification_questions=asked_questions,
        clarification_answers=list(state.get("clarification_answers") or []),
        postings_fetched=fetched_count,
        postings_analysed=relevant_count,
        assumptions=list(analysis.get("assumptions") or []),
        limitations=limitations,
        failures=prior_failures,
        data_limited=data_limited,
    )

    if relevant_count == 0:
        fetch_errors = [n for n in prior_failures if "fetch_postings" in n.lower()]
        if fetch_errors:
            reason_summary = fetch_errors[-1].split("->", 1)[-1].strip()
            default_summary = (
                f"No data retrieved for {role} in {location} ({reason_summary}); "
                f"market metrics remain empty with data_limited=True. "
                f"Hiring outlook is rated {outlook.rating} as a demand-side proxy."
            )
        else:
            default_summary = (
                f"No data retrieved (0 relevant advertised postings found) for {role} in {location} "
                f"after search broadening, so market metrics remain empty with data_limited=True. "
                f"Hiring outlook is rated {outlook.rating} as a demand-side proxy."
            )
    elif data_limited:
        pay_phrase = (
            f"only {n_disclosed} of {relevant_count} postings disclose pay"
            if c4 == "Low"
            else f"{n_disclosed} disclosed salaries"
        )
        default_summary = (
            f"Limited data was found for {role} in {location}, with {relevant_count} relevant advertised postings "
            f"analysed after search broadening (data_limited=True). "
            f"Hiring outlook is rated {outlook.rating} based on {within_14} recent 14-day postings and {pay_phrase}."
        )
    else:
        skill_phrase = skills_list[0]["skill"] if skills_list else "core analytical skills"
        if c4 == "Low":
            sal_phrase = f"only {n_disclosed} of {relevant_count} postings disclose pay"
        elif n_disclosed > 0:
            sal_phrase = f"median annual pay of {currency} {comp['median']:,.0f} across {n_disclosed} disclosed postings"
        else:
            sal_phrase = f"only 0 of {relevant_count} postings disclose pay"
        default_summary = (
            f"The {location} market for {role} shows {relevant_count} relevant advertised postings across {unique_emp} employers, "
            f"with {within_14} posted in the last 14 days. "
            f"Demand centers on {skill_phrase}, with {sal_phrase} and a {outlook.rating} demand-side hiring outlook."
        )

    allowed_numbers: set[float] = {float(relevant_count), float(fetched_count), float(within_14), float(unique_emp), float(n_disclosed), 14.0}
    for cand in candidates:
        allowed_numbers.update(_extract_numbers(cand.text))
    allowed_numbers.update(_extract_numbers(default_summary))
    allowed_numbers.update(_extract_numbers(outlook.reason))
    for s in skills_list:
        allowed_numbers.add(float(s["count"]))
        allowed_numbers.add(float(s["pct"]))
    for key in ("min", "max", "median", "q1", "q3", "pct_disclosed"):
        if comp.get(key) is not None:
            allowed_numbers.add(float(comp[key]))

    return {
        "candidates": candidates,
        "recommendations": recommendations,
        "outlook": outlook,
        "run_notes": run_notes_model,
        "default_summary": default_summary,
        "allowed_numbers": allowed_numbers,
        "comp_confidence": c4,
        "skills_confidence": skills_conf,
        "n_disclosed": n_disclosed,
        "relevant_count": relevant_count,
        "comp": comp,
        "facts_payload": {
            "role": role,
            "location": location,
            "data_limited": data_limited,
            "postings_analysed": relevant_count,
            "n_disclosed": n_disclosed,
            "compensation_confidence": c4,
            "skills_confidence": skills_conf,
            "outlook_rating": outlook.rating,
            "outlook_reason": outlook.reason,
            "top_skills": recommendations.top_skills,
            "insight_candidates": [c.model_dump() for c in candidates],
        },
    }


def _numbers_match_facts(
    narrative: BriefNarrative,
    expected_count: int,
    allowed_numbers: set[float],
) -> str | None:
    """Return error string if narrative length differs or unverified numbers appear."""
    if len(narrative.insight_texts) != expected_count:
        return (
            f"Expected {expected_count} insight_texts, got {len(narrative.insight_texts)}"
        )
    for label, text in [("summary", narrative.summary)] + [
        (f"insight[{i}]", t) for i, t in enumerate(narrative.insight_texts)
    ]:
        for num in _extract_numbers(text):
            if not any(abs(num - allowed) <= 0.05 for allowed in allowed_numbers):
                return f"Unverified number {num} found in {label}: {text!r}"
    return None


_INTENSITY_ADVERB_RE = re.compile(
    r"\b(highly|extremely|very|intensely)\b",
    re.IGNORECASE,
)


def _validate_brief_wording(
    narrative: BriefNarrative,
    recommendations: Recommendations,
    *,
    comp_confidence: str,
    skills_confidence: str,
    n_disclosed: int,
    relevant_count: int,
    comp: dict[str, Any],
    outlook_rating: str = "Competitive",
) -> str | None:
    """Validate low-confidence pay summary rules, outlook intensity, and indicative labels."""
    if outlook_rating != "Hard to fill":
        intensity_match = _INTENSITY_ADVERB_RE.search(narrative.summary)
        if intensity_match:
            return (
                f"Unsupported intensity word '{intensity_match.group(1)}' in summary for "
                f"outlook rating '{outlook_rating}'; match the computed rating without exaggeration."
            )

    if comp_confidence == "Low":
        summary_lower = narrative.summary.lower()
        allowed_phrase = f"only {n_disclosed} of {relevant_count} postings disclose pay"
        if "median" in summary_lower or re.search(r"\bq[13]\b", summary_lower):
            return (
                f"Low compensation confidence: summary must not state median/quartiles; "
                f"mention pay only as '{allowed_phrase}'."
            )
        salary_nums = {
            float(comp[k])
            for k in ("min", "max", "median", "q1", "q3")
            if comp.get(k) is not None
        }
        protected_counts = {float(relevant_count), float(n_disclosed), 14.0}
        for num in _extract_numbers(narrative.summary):
            if num in protected_counts:
                continue
            if any(abs(num - s) <= 0.05 for s in salary_nums):
                return (
                    f"Low compensation confidence: summary must not state salary number {num}; "
                    f"mention pay only as '{allowed_phrase}'."
                )
        if re.search(
            r"\b(pay|salary|salaries|compensation|disclos\w*|inr|usd|gbp)\b",
            narrative.summary,
            re.IGNORECASE,
        ) and allowed_phrase not in summary_lower:
            return (
                f"Low compensation confidence: summary may mention pay only as '{allowed_phrase}'."
            )

    if n_disclosed < 10:
        expected_label = f"indicative ({n_disclosed} postings)"
        if expected_label not in recommendations.salary_band.basis.lower():
            return f"Salary band basis must include '{expected_label}'."

    if skills_confidence == "Low" and recommendations.top_skills:
        expected_skills_note = "indicative; lower bound from truncated snippets"
        if recommendations.skills_note != expected_skills_note:
            return f"Top skills recommendation must include note '{expected_skills_note}'."

    return None


def write_brief(state: ScoutState) -> dict:
    """Build MarketBrief from analysis facts using LLM narrative phrasing + validation + fallback."""
    facts = _build_brief_facts(state)
    candidates: list[Insight] = facts["candidates"]
    recommendations: Recommendations = facts["recommendations"]
    outlook: HiringOutlook = facts["outlook"]
    run_notes_model: RunNotes = facts["run_notes"]
    allowed_numbers: set[float] = facts["allowed_numbers"]
    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    messages: list[Any] = [
        SystemMessage(content=_BRIEF_SYSTEM_PROMPT),
        HumanMessage(content="Facts JSON:\n" + json.dumps(facts["facts_payload"])),
    ]

    brief: MarketBrief | None = None
    last_error = ""
    node_notes: list[str] = []

    for attempt in range(3):  # 1 initial + up to 2 retries
        try:
            structured_llm = get_llm().with_structured_output(BriefNarrative)
            narrative = structured_llm.invoke(messages)
            if not isinstance(narrative, BriefNarrative):
                narrative = BriefNarrative.model_validate(narrative)

            mismatch_err = _numbers_match_facts(narrative, len(candidates), allowed_numbers)
            if mismatch_err:
                raise ValueError(mismatch_err)

            updated_recs = Recommendations(
                job_title=narrative.suggested_job_title.strip() or recommendations.job_title,
                salary_band=recommendations.salary_band,
                top_skills=recommendations.top_skills,
                skills_note=recommendations.skills_note,
            )

            wording_err = _validate_brief_wording(
                narrative,
                updated_recs,
                comp_confidence=facts["comp_confidence"],
                skills_confidence=facts["skills_confidence"],
                n_disclosed=facts["n_disclosed"],
                relevant_count=facts["relevant_count"],
                comp=facts["comp"],
                outlook_rating=outlook.rating,
            )
            if wording_err:
                raise ValueError(wording_err)

            updated_insights = [
                Insight(
                    text=narrative.insight_texts[i],
                    confidence=cand.confidence,
                    confidence_reason=cand.confidence_reason,
                    n_postings=cand.n_postings,
                    metric=cand.metric,
                )
                for i, cand in enumerate(candidates)
            ]
            brief = MarketBrief(
                summary=narrative.summary,
                insights=updated_insights,
                recommendations=updated_recs,
                hiring_outlook=outlook,
                run_notes=run_notes_model,
                generated_at=generated_at,
            )
            node_notes.append(
                f"write_brief: validated MarketBrief via LLM narrative (attempt {attempt + 1})"
            )
            break
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            messages.append(
                HumanMessage(
                    content=(
                        f"Your previous output failed validation ({last_error}). "
                        f"Return {len(candidates)} insight_texts using ONLY numbers from Facts JSON, "
                        "and a 2-3 sentence summary."
                    )
                )
            )

    if brief is None:
        failure_msg = f"write_brief: LLM narrative failed after retries ({last_error}); used deterministic brief"
        run_notes_model.failures.append(failure_msg)
        node_notes.append(failure_msg)
        brief = MarketBrief(
            summary=facts["default_summary"],
            insights=candidates,
            recommendations=recommendations,
            hiring_outlook=outlook,
            run_notes=run_notes_model,
            generated_at=generated_at,
        )

    return {
        "final_report": brief.model_dump(),
        "run_notes": node_notes,
    }


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "market_brief"


def _format_brief_markdown(brief: MarketBrief) -> str:
    lines: list[str] = []
    rec = brief.recommendations
    rn = brief.run_notes

    lines.append(f"# Talent Market Brief: {rec.job_title}")
    lines.append(f"_Generated at: {brief.generated_at}_")
    lines.append("")

    if rn.data_limited:
        lines.append("> **Data Limited:** Relevant postings remain below target after broadening; treat findings as directional.")
        lines.append("")

    lines.append("## Executive Summary")
    lines.append(brief.summary)
    lines.append("")

    lines.append("## Key Insights")
    lines.append("| Metric | Insight | Confidence | Basis (n) |")
    lines.append("|---|---|---|---|")
    for ins in brief.insights:
        safe_text = ins.text.replace("|", "\\|")
        lines.append(
            f"| {ins.metric} | {safe_text} | {ins.confidence} ({ins.confidence_reason}) | {ins.n_postings} |"
        )
    lines.append("")

    lines.append("## Recommendations")
    lines.append(f"- **Suggested Job Title:** {rec.job_title}")
    sb = rec.salary_band
    if sb.min is not None and sb.max is not None:
        band_str = f"{sb.currency} {sb.min:,.0f} - {sb.max:,.0f} ({sb.period}; {sb.basis})"
    else:
        band_str = f"N/A ({sb.currency}; {sb.basis})"
    lines.append(f"- **Salary Band:** {band_str}")
    skills_str = ", ".join(rec.top_skills) if rec.top_skills else "None extracted"
    if rec.skills_note:
        lines.append(f"- **Top Skills ({rec.skills_note}):** {skills_str}")
    else:
        lines.append(f"- **Top Skills:** {skills_str}")
    lines.append("")

    lines.append("## Hiring Outlook")
    lines.append(f"- **Rating:** {brief.hiring_outlook.rating}")
    lines.append(f"- **Reason:** {brief.hiring_outlook.reason}")
    lines.append("")

    lines.append("## Run Notes & Methodology")
    lines.append(f"- **Original Request:** {rn.original_request}")
    lines.append(f"- **Postings Fetched / Analysed:** {rn.postings_fetched} / {rn.postings_analysed}")
    lines.append(f"- **Data Limited:** {rn.data_limited}")
    q_display = (
        "; ".join(rn.clarification_questions)
        if rn.clarification_questions
        else "None, request was clear"
    )
    a_display = (
        "; ".join(rn.clarification_answers)
        if rn.clarification_answers
        else "None, request was clear"
    )
    lines.append(f"- **Clarification Questions:** {q_display}")
    lines.append(f"- **Clarification Answers:** {a_display}")
    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")
    if rn.limitations:
        lines.append("- **Limitations:**")
        for lim in rn.limitations:
            lines.append(f"  - {lim}")
    if rn.failures:
        lines.append("- **Failures / Fallbacks:**")
        for fail in rn.failures:
            lines.append(f"  - {fail}")
    lines.append("")

    return "\n".join(lines)


def render_outputs(state: ScoutState) -> dict:
    """Write brief.json, brief.md, and postings.json to outputs/<timestamp>_<slug>/."""
    report_dict = dict(state.get("final_report") or {})
    brief = MarketBrief.model_validate(report_dict)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = _slugify(f"{state.get('role') or brief.recommendations.job_title}_{state.get('location') or 'market'}")
    out_dir = OUTPUTS_DIR / f"{ts}_{slug}"
    out_dir.mkdir(parents=True, exist_ok=True)

    brief_json_path = out_dir / "brief.json"
    brief_md_path = out_dir / "brief.md"
    postings_json_path = out_dir / "postings.json"
    analysis_json_path = out_dir / "analysis.json"

    brief_json_path.write_text(json.dumps(brief.model_dump(), indent=2), encoding="utf-8")
    brief_md_path.write_text(_format_brief_markdown(brief), encoding="utf-8")
    analysis_json_path.write_text(
        json.dumps(state.get("analysis") or {}, indent=2, default=str),
        encoding="utf-8",
    )

    trace_postings = [
        {
            "id": p.get("id"),
            "title": p.get("title"),
            "company": p.get("company"),
            "location": p.get("location"),
            "salary_min": p.get("salary_min"),
            "salary_max": p.get("salary_max"),
            "salary_is_predicted": p.get("salary_is_predicted"),
            "created": p.get("created"),
            "redirect_url": p.get("redirect_url"),
            "raw": p.get("raw"),
        }
        for p in (state.get("postings") or [])
    ]
    postings_json_path.write_text(json.dumps(trace_postings, indent=2), encoding="utf-8")

    report_dict["output_dir"] = str(out_dir)
    report_dict["brief_json_path"] = str(brief_json_path)
    report_dict["brief_md_path"] = str(brief_md_path)
    report_dict["postings_json_path"] = str(postings_json_path)
    report_dict["analysis_json_path"] = str(analysis_json_path)
    report_dict["rendered"] = True

    return {
        "final_report": report_dict,
        "run_notes": [
            f"render_outputs: wrote brief.json, brief.md, postings.json, analysis.json to {out_dir}"
        ],
    }
