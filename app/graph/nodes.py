"""Stub graph nodes for offline routing and workflow skeleton verification."""

from __future__ import annotations

from app.graph.state import ScoutState

# TEST STUB configuration: replace with real Adzuna API fetching in a later milestone.
STUB_POSTING_COUNT: int = 35

_VAGUE_ROLES: frozenset[str] = frozenset({"engineer", "developer", "manager", "analyst"})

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


def intake(state: ScoutState) -> dict:
    """Parse raw 'role, location' input on the first comma."""
    raw = state.get("request_raw", "").strip()
    if "," in raw:
        role_part, location_part = raw.split(",", 1)
        role = role_part.strip() or None
        location = location_part.strip() or None
    else:
        role = raw or None
        location = None

    return {
        "role": role,
        "location": location,
        "retry_count": state.get("retry_count", 0),
        "run_notes": [f"intake: parsed role={role!r}, location={location!r}"],
    }


def assess_clarity(state: ScoutState) -> dict:
    """Flag vague single-word roles or US-state-only locations with 1-3 questions."""
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    questions: list[str] = []

    if not role or role.lower() in _VAGUE_ROLES:
        questions.append(
            f"What specific specialization and seniority are you targeting for '{role or 'this role'}'?"
        )

    if not location or location.lower() in _US_STATE_NAMES:
        questions.append(
            f"Which specific city/metro area in '{location or 'your target region'}' (or remote) should we search?"
        )

    questions = questions[:3]
    status = "ambiguous" if questions else "clear"
    return {
        "clarification_questions": questions,
        "run_notes": [
            f"assess_clarity: marked {status} ({len(questions)} question(s))"
        ],
    }


def clarify(state: ScoutState) -> dict:
    """Stub clarification node returning placeholder answers without HITL interrupt."""
    questions = state.get("clarification_questions", [])
    answers = [f"[stub answer for: {q}]" for q in questions]
    return {
        "clarification_answers": answers,
        "run_notes": [f"clarify: recorded {len(answers)} stub answer(s)"],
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
        "run_notes": [f"plan_search: created plan for what={plan['what']!r}, where={plan['where']!r}"],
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
        "run_notes": [f"fetch_postings [TEST STUB]: returned {len(fake_postings)} fake postings"],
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
