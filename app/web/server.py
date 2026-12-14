"""FastAPI server providing SSE streaming runs, HITL resume, stop signal, sample replay, and static UI."""

from __future__ import annotations

import hmac
import json
import os
import queue
import re
import threading
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from app.config import (
    COUNTRY_CURRENCY_MAP,
    get_live_access_code,
    get_live_runs_per_day,
    get_max_parallel_batches,
    is_fresh_adzuna_allowed,
    is_hosted_demo,
    is_memory_enabled,
)
from app.graph.nodes import _format_brief_markdown
from app.graph.workflow import build_graph
from app.main import stream_graph_pass
from app.memory import (
    DEFAULT_USER_ID,
    forget_preferences,
    get_store,
    load_preferences_from_store,
)
from app.schemas.market_brief import MarketBrief
from app.services.demand_analysis import analyze_demand
from app.services.salary_analysis import analyze_salaries
from app.services.skill_aliases import extract_skills_keywords
from app.services.skill_analysis import _strip_html

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLES_DIR: Path = PROJECT_ROOT / "samples"
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"

MAX_REQUEST_CHARS: int = 300
MAX_ANSWER_CHARS: int = 300
RUN_TIMEOUT_SECONDS: float = float(os.getenv("WEB_RUN_TIMEOUT_SECONDS", "120"))

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SAFE_SAMPLE_NAME_RE = re.compile(r"^[a-z0-9_-]+$")
_SECRET_QUERY_RE = re.compile(r"(app_key|app_id|key|api_key)=([^&\s]+)", re.IGNORECASE)
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
_INSIGHT_SKILL_COUNT_RE = re.compile(r"([A-Za-z0-9.+#/\-\s]+?)\s*\((\d+),\s*[\d.]+%\)")

_CHECKPOINTER = MemorySaver()
_WEB_GRAPH = build_graph(checkpointer=_CHECKPOINTER, store=get_store())

_STATE_LOCK = threading.Lock()
_ACTIVE_RUN_ID: str | None = None
_ACTIVE_THREAD_ID: str | None = None
_ACTIVE_CANCEL_EVENT: threading.Event | None = None
_PAUSED_RUNS: dict[str, dict[str, Any]] = {}
_DAILY_RUN_DATE: date | None = None
_DAILY_RUN_COUNT: int = 0


def _utc_today() -> date:
    """Return the current UTC calendar date (isolated helper for midnight reset testing)."""
    return datetime.now(timezone.utc).date()


def get_web_graph():
    """Return the shared MemorySaver-backed compiled LangGraph instance."""
    return _WEB_GRAPH


def reset_web_runtime() -> None:
    """Reset in-process checkpointer, active run state, daily quota counter, and paused registry (for tests)."""
    global _CHECKPOINTER, _WEB_GRAPH, _ACTIVE_RUN_ID, _ACTIVE_THREAD_ID, _ACTIVE_CANCEL_EVENT
    global _DAILY_RUN_DATE, _DAILY_RUN_COUNT
    with _STATE_LOCK:
        _CHECKPOINTER = MemorySaver()
        _WEB_GRAPH = build_graph(checkpointer=_CHECKPOINTER, store=get_store())
        _ACTIVE_RUN_ID = None
        _ACTIVE_THREAD_ID = None
        _ACTIVE_CANCEL_EVENT = None
        _PAUSED_RUNS.clear()
        _DAILY_RUN_DATE = None
        _DAILY_RUN_COUNT = 0


def _try_begin_active_run(
    thread_id: str,
    *,
    consume_daily_quota: bool = False,
) -> tuple[str | None, threading.Event | None, str | None]:
    """Atomically check active lock and optional hosted daily cap, returning (run_id, cancel_event, error_kind)."""
    global _ACTIVE_RUN_ID, _ACTIVE_THREAD_ID, _ACTIVE_CANCEL_EVENT
    global _DAILY_RUN_DATE, _DAILY_RUN_COUNT
    with _STATE_LOCK:
        if _ACTIVE_RUN_ID is not None:
            return None, None, "busy"
        if consume_daily_quota and is_hosted_demo():
            today = _utc_today()
            if _DAILY_RUN_DATE != today:
                _DAILY_RUN_DATE = today
                _DAILY_RUN_COUNT = 0
            daily_cap = get_live_runs_per_day()
            if _DAILY_RUN_COUNT >= daily_cap:
                return None, None, "daily_cap"
            _DAILY_RUN_COUNT += 1
        run_id = str(uuid.uuid4())
        cancel_event = threading.Event()
        _ACTIVE_RUN_ID = run_id
        _ACTIVE_THREAD_ID = thread_id
        _ACTIVE_CANCEL_EVENT = cancel_event
        return run_id, cancel_event, None


def _verify_hosted_access_code(provided_code: str | None) -> JSONResponse | None:
    """Enforce X-Access-Code in hosted mode using constant-time comparison."""
    if not is_hosted_demo():
        return None
    expected = get_live_access_code()
    if not expected:
        return JSONResponse(
            status_code=503,
            content={
                "detail": (
                    "Live runs are disabled on this hosted demo because LIVE_ACCESS_CODE is not configured. "
                    "You can still replay the saved runs or run the project locally."
                )
            },
        )
    candidate = (provided_code or "").strip()
    if not candidate or not hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8")):
        return JSONResponse(
            status_code=403,
            content={"detail": "Valid access code required to run live queries on this hosted demo."},
        )
    return None


def _release_active_run(run_id: str) -> None:
    """Release the active-run slot only if it still belongs to `run_id`."""
    global _ACTIVE_RUN_ID, _ACTIVE_THREAD_ID, _ACTIVE_CANCEL_EVENT
    with _STATE_LOCK:
        if _ACTIVE_RUN_ID == run_id:
            _ACTIVE_RUN_ID = None
            _ACTIVE_THREAD_ID = None
            _ACTIVE_CANCEL_EVENT = None


def _sanitize_text(value: str, *, max_len: int, field_name: str) -> str:
    cleaned = _CONTROL_CHARS_RE.sub("", value or "")
    cleaned = _HTML_TAG_RE.sub("", cleaned).strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length of {max_len} characters.")
    return cleaned


def _scrub_secrets(text: str) -> str:
    """Remove any configured secret values or key-like tokens from strings sent to clients."""
    scrubbed = str(text or "")
    for env_key in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "LIVE_ACCESS_CODE"):
        val = os.getenv(env_key, "").strip()
        if val:
            scrubbed = scrubbed.replace(val, "[REDACTED]")
    scrubbed = _GOOGLE_KEY_RE.sub("[REDACTED]", scrubbed)
    scrubbed = _SECRET_QUERY_RE.sub(r"\1=[REDACTED]", scrubbed)
    return scrubbed


def _scrub_payload(value: Any) -> Any:
    """Recursively scrub secrets from any JSON-serializable response structure."""
    if isinstance(value, str):
        return _scrub_secrets(value)
    if isinstance(value, list):
        return [_scrub_payload(item) for item in value]
    if isinstance(value, dict):
        return {k: _scrub_payload(v) for k, v in value.items()}
    return value


def _format_sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _country_from_currency(currency: str | None) -> str:
    cur = (currency or "").strip().upper()
    for code, curr_code in COUNTRY_CURRENCY_MAP.items():
        if curr_code == cur:
            return code
    return "in"


class StartRunRequest(BaseModel):
    """Validated request body for starting a live scout run."""

    request: str = Field(description="Job role and location search query.")
    approve_plan: bool = Field(
        default=False,
        description="When True, pause after plan_search so the user can approve or edit SearchPlan.",
    )

    @field_validator("request")
    @classmethod
    def _validate_request(cls, value: str) -> str:
        return _sanitize_text(value, max_len=MAX_REQUEST_CHARS, field_name="request")


class ResumeRunRequest(BaseModel):
    """Request body for resuming either a clarification pause or a plan_approval pause."""

    thread_id: str = Field(description="UUID thread_id returned by an interrupt event.")
    answers: list[str] | None = Field(
        default=None,
        description="Clarification answers (1-5 strings) when resuming a clarification pause.",
    )
    plan_decision: dict[str, Any] | None = Field(
        default=None,
        description="Approval or edit payload when resuming a plan_approval pause.",
    )

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        cleaned = (value or "").strip()
        try:
            uuid.UUID(cleaned)
        except ValueError as exc:
            raise ValueError("thread_id must be a valid UUID.") from exc
        return cleaned


def _validate_resume_payload(
    expected_kind: str,
    body: ResumeRunRequest,
) -> tuple[Any, str | None]:
    """Validate resume payload shape matches the pending interrupt kind, returning (resume_val, err)."""
    if expected_kind == "plan_approval":
        if body.answers is not None or body.plan_decision is None or not isinstance(body.plan_decision, dict):
            return (
                None,
                "This paused run requires a 'plan_decision' object ({'action': 'approve' | 'edit', ...}).",
            )
        raw_action = body.plan_decision.get("action")
        if not isinstance(raw_action, str):
            return None, "plan_decision.action must be 'approve' or 'edit'."
        action = raw_action.strip().lower()
        if action not in {"approve", "edit"}:
            return None, "plan_decision.action must be 'approve' or 'edit'."
        if action == "approve":
            return {"action": "approve"}, None

        cleaned_decision: dict[str, Any] = {"action": "edit"}
        if "title_variants" in body.plan_decision and body.plan_decision["title_variants"] is not None:
            raw_variants = body.plan_decision["title_variants"]
            if not isinstance(raw_variants, list) or not raw_variants:
                return None, "plan_decision.title_variants must be a non-empty list of strings."
            cleaned_variants: list[str] = []
            for idx, v in enumerate(raw_variants, start=1):
                if not isinstance(v, str):
                    return None, f"plan_decision.title_variants[{idx}] must be a string."
                try:
                    cleaned_variants.append(
                        _sanitize_text(v, max_len=120, field_name=f"title_variant[{idx}]")
                    )
                except ValueError as exc:
                    return None, str(exc)
            cleaned_decision["title_variants"] = cleaned_variants

        if "location" in body.plan_decision and body.plan_decision["location"] is not None:
            raw_loc = body.plan_decision["location"]
            if not isinstance(raw_loc, str):
                return None, "plan_decision.location must be a non-empty string."
            try:
                cleaned_decision["location"] = _sanitize_text(
                    raw_loc, max_len=120, field_name="location"
                )
            except ValueError as exc:
                return None, str(exc)

        if "max_days_old" in body.plan_decision and body.plan_decision["max_days_old"] is not None:
            raw_days = body.plan_decision["max_days_old"]
            if isinstance(raw_days, bool) or not isinstance(raw_days, int):
                return None, "plan_decision.max_days_old must be an integer."
            cleaned_decision["max_days_old"] = raw_days

        if "target_postings" in body.plan_decision and body.plan_decision["target_postings"] is not None:
            raw_target = body.plan_decision["target_postings"]
            if isinstance(raw_target, bool) or not isinstance(raw_target, int):
                return None, "plan_decision.target_postings must be an integer."
            cleaned_decision["target_postings"] = raw_target

        return cleaned_decision, None

    # expected_kind == "clarification"
    if body.plan_decision is not None or body.answers is None or not isinstance(body.answers, list):
        return (
            None,
            "This paused run requires clarification answers ('answers': list of 1-5 strings).",
        )
    if not (1 <= len(body.answers) <= 5):
        return None, "answers must contain between 1 and 5 responses."
    cleaned_answers: list[str] = []
    for idx, ans in enumerate(body.answers, start=1):
        if not isinstance(ans, str):
            return None, f"answer[{idx}] must be a string."
        try:
            cleaned_answers.append(
                _sanitize_text(ans, max_len=MAX_ANSWER_CHARS, field_name=f"answer[{idx}]")
            )
        except ValueError as exc:
            return None, str(exc)
    return cleaned_answers, None


class StopRunRequest(BaseModel):
    """Optional body identifying a thread to cancel."""

    thread_id: str | None = None


def _stream_graph_execution(
    *,
    payload: Any,
    thread_id: str,
    run_meta: dict[str, Any],
    run_id: str,
    cancel_event: threading.Event,
) -> Iterator[str]:
    """Execute one graph pass on a worker thread, yielding SSE events cleanly with timeout/stop."""
    graph = get_web_graph()
    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": get_max_parallel_batches(),
    }
    event_q: queue.Queue[tuple[str, Any]] = queue.Queue()

    def _worker() -> None:
        try:
            for ev_kind, ev_data in stream_graph_pass(graph, payload, thread_id=thread_id):
                if cancel_event.is_set():
                    break
                event_q.put((ev_kind, ev_data))
            event_q.put(("stream_end", None))
        except Exception as exc:
            event_q.put(("exc", exc))

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    pass_started_at = time.monotonic()
    interrupt_payload: dict[str, Any] | None = None

    try:
        while True:
            if cancel_event.is_set():
                yield _format_sse(
                    {
                        "type": "error",
                        "stopped": True,
                        "message": (
                            "Run stopped by user. Any in-flight API call cannot be aborted "
                            "and may complete in the background."
                        ),
                    }
                )
                return

            elapsed_pass = time.monotonic() - pass_started_at
            remaining = RUN_TIMEOUT_SECONDS - elapsed_pass
            if remaining <= 0:
                cancel_event.set()
                yield _format_sse(
                    {
                        "type": "error",
                        "message": f"Run timed out after {int(RUN_TIMEOUT_SECONDS)}s.",
                    }
                )
                return

            try:
                kind, item = event_q.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                continue

            if cancel_event.is_set():
                yield _format_sse(
                    {
                        "type": "error",
                        "stopped": True,
                        "message": (
                            "Run stopped by user. Any in-flight API call cannot be aborted "
                            "and may complete in the background."
                        ),
                    }
                )
                return

            if kind == "exc":
                exc = item
                safe_msg = _scrub_secrets(f"{type(exc).__name__}: {exc}")[:240]
                yield _format_sse({"type": "error", "message": safe_msg})
                return

            if kind == "stream_end":
                break

            if kind == "node":
                node_name, node_payload = item
                run_meta["node_order"].append(node_name)
                new_notes: list[str] = []
                if isinstance(node_payload, dict):
                    for stat_key in (
                        "retry_count",
                        "fetched_count",
                        "unique_count",
                        "relevant_count",
                    ):
                        if stat_key in node_payload and node_payload[stat_key] is not None:
                            run_meta["counts"][stat_key] = int(node_payload[stat_key])
                    raw_notes = node_payload.get("run_notes") or []
                    if isinstance(raw_notes, list):
                        new_notes = [_scrub_secrets(str(n)) for n in raw_notes]

                yield _format_sse(
                    {
                        "type": "node",
                        "thread_id": thread_id,
                        "node": node_name,
                        "summary": new_notes,
                        "counts": dict(run_meta["counts"]),
                    }
                )
            elif kind == "interrupt":
                run_meta["interrupt_fired"] = True
                if thread_id not in run_meta["pause_thread_ids"]:
                    run_meta["pause_thread_ids"].append(thread_id)
                interrupt_payload = dict(item) if isinstance(item, dict) else {
                    "kind": "clarification",
                    "questions": list(item),
                }
                break

        run_meta["elapsed_seconds"] = float(run_meta.get("elapsed_seconds", 0.0)) + (
            time.monotonic() - pass_started_at
        )

        if interrupt_payload is not None:
            interrupt_kind = str(interrupt_payload.get("kind") or "clarification")
            run_meta.setdefault("pause_kinds", []).append(interrupt_kind)
            run_meta["pending_interrupt_kind"] = interrupt_kind

            if interrupt_kind == "plan_approval":
                with _STATE_LOCK:
                    _PAUSED_RUNS[thread_id] = run_meta
                yield _format_sse(
                    _scrub_payload(
                        {
                            "type": "interrupt",
                            "kind": "plan_approval",
                            "thread_id": thread_id,
                            "plan": dict(interrupt_payload.get("plan") or {}),
                            "round": 1,
                        }
                    )
                )
                return

            interrupted_questions = [str(q) for q in interrupt_payload.get("questions", [])]
            run_meta["clarification_round"] = int(run_meta.get("clarification_round", 0)) + 1
            run_meta["asked_questions"].extend(interrupted_questions)
            with _STATE_LOCK:
                _PAUSED_RUNS[thread_id] = run_meta
            yield _format_sse(
                {
                    "type": "interrupt",
                    "kind": "clarification",
                    "thread_id": thread_id,
                    "questions": interrupted_questions,
                    "round": run_meta["clarification_round"],
                }
            )
            return

        snapshot = graph.get_state(config)
        final_state = dict(snapshot.values or {})
        report_dict = dict(final_state.get("final_report") or {})
        brief_model = MarketBrief.model_validate(report_dict)
        brief_json = brief_model.model_dump()

        output_dir = report_dict.get("output_dir") or ""
        brief_md_path = report_dict.get("brief_md_path")
        if brief_md_path and Path(brief_md_path).exists():
            markdown_text = Path(brief_md_path).read_text(encoding="utf-8")
        else:
            markdown_text = _format_brief_markdown(brief_model)

        graph_trace = {
            "node_order": list(run_meta["node_order"]),
            "interrupt_fired": bool(run_meta["interrupt_fired"]),
            "interrupt_count": len(run_meta.get("pause_kinds") or []),
            "pause_kinds": list(run_meta.get("pause_kinds") or []),
            "thread_id": thread_id,
            "pause_thread_id": (
                run_meta["pause_thread_ids"][0] if run_meta["pause_thread_ids"] else None
            ),
            "resume_thread_id": (
                run_meta["resume_thread_ids"][-1] if run_meta["resume_thread_ids"] else None
            ),
            "pause_thread_ids": list(run_meta["pause_thread_ids"]),
            "resume_thread_ids": list(run_meta["resume_thread_ids"]),
            "retry_count": int(
                final_state.get("retry_count") or run_meta["counts"]["retry_count"]
            ),
            "fetched_count": int(
                final_state.get("fetched_count") or run_meta["counts"]["fetched_count"]
            ),
            "unique_count": int(
                final_state.get("unique_count") or run_meta["counts"]["unique_count"]
            ),
            "relevant_count": int(
                final_state.get("relevant_count") or run_meta["counts"]["relevant_count"]
            ),
        }

        analysis = dict(final_state.get("analysis") or {})
        analysis_summary = {
            "demand": analysis.get("demand") or {},
            "compensation": analysis.get("compensation") or {},
            "skills": analysis.get("skills") or {},
            "batches": analysis.get("batches", 0),
            "assumptions": analysis.get("assumptions") or [],
            "notes": analysis.get("notes") or [],
        }

        yield _format_sse(
            _scrub_payload(
                {
                    "type": "done",
                    "thread_id": thread_id,
                    "brief": brief_json,
                    "output_dir": output_dir,
                    "markdown": markdown_text,
                    "graph_trace": graph_trace,
                    "analysis": analysis_summary,
                    "skills_ranked_only": False,
                    "elapsed_seconds": round(float(run_meta["elapsed_seconds"]), 1),
                    "full_run_notes": final_state.get("run_notes") or [],
                }
            )
        )
    finally:
        if interrupt_payload is None or cancel_event.is_set():
            with _STATE_LOCK:
                _PAUSED_RUNS.pop(thread_id, None)
        _release_active_run(run_id)


def _compute_keyword_skills_only(postings: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic keyword-only skill aggregation matching skill_analysis without LLM calls."""
    if not postings:
        return {
            "total_analysed": 0,
            "batches": 0,
            "short_descriptions_count": 0,
            "short_descriptions_pct": 0.0,
            "avg_description_chars": 0,
            "skills": [],
            "by_skill": {},
            "notes": [],
        }

    skills_by_posting: dict[str, set[str]] = {}
    unique_ids: list[str] = []
    seen_ids: set[str] = set()
    short_desc_count = 0
    total_desc_chars = 0

    for idx, posting in enumerate(postings):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        unique_ids.append(pid)
        title = str(posting.get("title") or "")
        raw_obj = posting.get("raw") if isinstance(posting.get("raw"), dict) else {}
        desc_raw = posting.get("description") or raw_obj.get("description")
        desc_full = _strip_html(desc_raw, max_chars=10_000)
        total_desc_chars += len(desc_full)
        if len(desc_full) < 300:
            short_desc_count += 1
        desc_snippet = _strip_html(desc_raw, max_chars=1200)
        skills_by_posting[pid] = extract_skills_keywords(title, desc_snippet)

    total_analysed = len(unique_ids)
    skill_to_ids: dict[str, list[str]] = {}
    for pid in unique_ids:
        for skill in sorted(skills_by_posting.get(pid, set())):
            skill_to_ids.setdefault(skill, []).append(pid)

    ranked_skills: list[dict[str, Any]] = []
    by_skill: dict[str, dict[str, Any]] = {}
    for skill, pids in skill_to_ids.items():
        count = len(pids)
        pct = round((count / total_analysed) * 100.0, 2) if total_analysed > 0 else 0.0
        entry = {"skill": skill, "count": count, "pct": pct, "posting_ids": pids}
        ranked_skills.append(entry)
        by_skill[skill] = {"count": count, "pct": pct, "posting_ids": pids}

    ranked_skills.sort(key=lambda item: (-item["count"], item["skill"].lower()))
    by_skill_sorted = {item["skill"]: by_skill[item["skill"]] for item in ranked_skills}

    return {
        "total_analysed": total_analysed,
        "batches": 1,
        "short_descriptions_count": short_desc_count,
        "short_descriptions_pct": round((short_desc_count / total_analysed) * 100.0, 1),
        "avg_description_chars": round(total_desc_chars / total_analysed),
        "skills": ranked_skills,
        "by_skill": by_skill_sorted,
        "notes": [],
    }


def reconcile_replayed_skills(
    replayed_skills_data: dict[str, Any], brief_data: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Compare replayed top-3 skill order and counts against brief.json; fall back to unpercented list if different."""
    brief_top_skills = [
        str(s) for s in (brief_data.get("recommendations", {}).get("top_skills") or [])
    ]
    replayed_list = list(replayed_skills_data.get("skills") or [])

    if not brief_top_skills:
        return replayed_skills_data, False

    top_n = min(3, len(brief_top_skills))
    replayed_names = [str(item.get("skill", "")).lower() for item in replayed_list[:top_n]]
    brief_names = [s.lower() for s in brief_top_skills[:top_n]]
    order_matches = len(replayed_list) >= top_n and replayed_names == brief_names

    counts_match = True
    if order_matches:
        top_skills_insight_text = ""
        for ins in brief_data.get("insights") or []:
            if ins.get("metric") == "top_skills":
                top_skills_insight_text = str(ins.get("text") or "")
                break
        if top_skills_insight_text:
            parsed_counts: dict[str, int] = {}
            for skill_raw, count_raw in _INSIGHT_SKILL_COUNT_RE.findall(top_skills_insight_text):
                parsed_counts[skill_raw.strip().lower()] = int(count_raw)
            for idx in range(top_n):
                name_key = brief_names[idx]
                if name_key in parsed_counts:
                    if int(replayed_list[idx].get("count") or 0) != parsed_counts[name_key]:
                        counts_match = False
                        break

    if order_matches and counts_match:
        return replayed_skills_data, False

    ranked_only_skills = [{"skill": s, "count": None, "pct": None} for s in brief_top_skills]
    updated = dict(replayed_skills_data)
    updated["skills"] = ranked_only_skills
    return updated, True


def rebuild_sample_analysis(
    sample_dir: Path, brief_data: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Load saved analysis.json or replay demand/salary/skills from postings.json with top-3 check."""
    analysis_file = sample_dir / "analysis.json"
    if analysis_file.exists():
        analysis_data = json.loads(analysis_file.read_text(encoding="utf-8"))
        return analysis_data, False

    postings_file = sample_dir / "postings.json"
    if not postings_file.exists():
        return {}, bool(brief_data.get("recommendations", {}).get("top_skills"))

    postings = json.loads(postings_file.read_text(encoding="utf-8"))
    gen_dt = datetime.fromisoformat(brief_data["generated_at"])
    currency = brief_data.get("recommendations", {}).get("salary_band", {}).get("currency")
    country = _country_from_currency(currency)

    demand = analyze_demand(postings, reference_date=gen_dt)
    comp = analyze_salaries(postings, country=country)
    replayed_skills = _compute_keyword_skills_only(postings)
    reconciled_skills, ranked_only = reconcile_replayed_skills(replayed_skills, brief_data)

    return {
        "demand": demand,
        "compensation": comp,
        "skills": reconciled_skills,
    }, ranked_only


app = FastAPI(title="Talent Market Scout API", version="1.0.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    """Serve the static single-page Web UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI assets not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Lightweight health endpoint exposing zero configuration secrets."""
    sample_names = (
        [
            p.name
            for p in sorted(SAMPLES_DIR.iterdir())
            if p.is_dir() and (p / "brief.json").exists()
        ]
        if SAMPLES_DIR.exists()
        else []
    )
    with _STATE_LOCK:
        is_active = _ACTIVE_RUN_ID is not None
    return {
        "status": "ok",
        "active_run": is_active,
        "samples_available": sample_names,
    }


@app.get("/api/config")
def get_public_config() -> dict[str, bool]:
    """Return non-secret runtime flags for frontend hosted/local mode rendering."""
    hosted = is_hosted_demo()
    return {
        "hosted": hosted,
        "live_requires_code": hosted,
        "fresh_allowed": True if not hosted else is_fresh_adzuna_allowed(),
    }


@app.get("/api/memory")
def get_memory_preferences() -> dict[str, Any]:
    """Return remembered currency/default_country preferences and enabled flag (no secrets)."""
    enabled = is_memory_enabled()
    if not enabled:
        return {
            "enabled": False,
            "currency": None,
            "default_country": None,
        }
    prefs = load_preferences_from_store(get_store(), user_id=DEFAULT_USER_ID)
    return {
        "enabled": True,
        "currency": prefs.get("currency"),
        "default_country": prefs.get("default_country"),
    }


@app.delete("/api/memory")
def delete_memory_preferences() -> dict[str, Any]:
    """Forget remembered preferences for the local user (disabled in hosted mode)."""
    enabled = is_memory_enabled()
    if not enabled:
        return {
            "enabled": False,
            "cleared": False,
            "currency": None,
            "default_country": None,
        }
    cleared = forget_preferences(get_store(), user_id=DEFAULT_USER_ID)
    return {
        "enabled": True,
        "cleared": bool(cleared),
        "currency": None,
        "default_country": None,
    }


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    """List saved reproducible sample runs available for zero-API replay."""
    items: list[dict[str, Any]] = []
    if SAMPLES_DIR.exists():
        for sample_dir in sorted(SAMPLES_DIR.iterdir()):
            if not sample_dir.is_dir():
                continue
            brief_file = sample_dir / "brief.json"
            trace_file = sample_dir / "graph_trace.json"
            questions_file = sample_dir / "questions.json"
            input_file = sample_dir / "input.txt"
            if not brief_file.exists():
                continue
            try:
                brief_data = json.loads(brief_file.read_text(encoding="utf-8"))
                trace_data = (
                    json.loads(trace_file.read_text(encoding="utf-8"))
                    if trace_file.exists()
                    else {}
                )
                questions_data = (
                    json.loads(questions_file.read_text(encoding="utf-8"))
                    if questions_file.exists()
                    else brief_data.get("run_notes", {}).get("clarification_questions", [])
                )
                req_text = (
                    input_file.read_text(encoding="utf-8").strip()
                    if input_file.exists()
                    else brief_data.get("run_notes", {}).get("original_request", sample_dir.name)
                )
                items.append(
                    {
                        "name": sample_dir.name,
                        "label": f"{sample_dir.name.replace('_', ' ').title()} ({req_text})",
                        "request": req_text,
                        "interrupt_fired": bool(trace_data.get("interrupt_fired")),
                        "questions_count": len(questions_data),
                        "relevant_count": int(
                            trace_data.get("relevant_count")
                            or brief_data.get("run_notes", {}).get("postings_analysed", 0)
                        ),
                        "outlook": brief_data.get("hiring_outlook", {}).get("rating", ""),
                    }
                )
            except Exception:
                continue
    return {"samples": items}


@app.get("/api/samples/{name}")
def get_sample(name: str) -> dict[str, Any]:
    """Return full artifacts for a named saved sample for zero-API UI replay."""
    if not _SAFE_SAMPLE_NAME_RE.match(name):
        raise HTTPException(status_code=400, detail="Invalid sample name.")

    sample_dir = (SAMPLES_DIR / name).resolve()
    if sample_dir.parent != SAMPLES_DIR.resolve() or not sample_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Sample '{name}' not found.")

    brief_file = sample_dir / "brief.json"
    if not brief_file.exists():
        raise HTTPException(status_code=404, detail=f"Sample '{name}' brief.json missing.")

    brief_data = json.loads(brief_file.read_text(encoding="utf-8"))
    brief_md = (
        (sample_dir / "brief.md").read_text(encoding="utf-8")
        if (sample_dir / "brief.md").exists()
        else ""
    )
    graph_trace = (
        json.loads((sample_dir / "graph_trace.json").read_text(encoding="utf-8"))
        if (sample_dir / "graph_trace.json").exists()
        else {}
    )
    questions = (
        json.loads((sample_dir / "questions.json").read_text(encoding="utf-8"))
        if (sample_dir / "questions.json").exists()
        else []
    )
    answers = (
        json.loads((sample_dir / "answers.json").read_text(encoding="utf-8"))
        if (sample_dir / "answers.json").exists()
        else []
    )
    run_notes_md = (
        (sample_dir / "run_notes.md").read_text(encoding="utf-8")
        if (sample_dir / "run_notes.md").exists()
        else ""
    )
    req_text = (
        (sample_dir / "input.txt").read_text(encoding="utf-8").strip()
        if (sample_dir / "input.txt").exists()
        else brief_data.get("run_notes", {}).get("original_request", "")
    )

    analysis_summary, skills_ranked_only = rebuild_sample_analysis(sample_dir, brief_data)

    run_notes_lines = [
        line[2:].strip()
        for line in run_notes_md.splitlines()
        if line.startswith("- ")
    ]

    return {
        "name": name,
        "request": req_text,
        "brief": brief_data,
        "markdown": brief_md,
        "graph_trace": graph_trace,
        "questions": questions,
        "answers": answers,
        "analysis": analysis_summary,
        "skills_ranked_only": skills_ranked_only,
        "full_run_notes": run_notes_lines,
    }


@app.post("/api/runs/start")
def start_run(
    body: StartRunRequest,
    x_access_code: str | None = Header(default=None, alias="X-Access-Code"),
):
    """Start a new graph run and stream SSE updates until completion, stop, or clarification interrupt."""
    auth_err = _verify_hosted_access_code(x_access_code)
    if auth_err is not None:
        return auth_err

    thread_id = str(uuid.uuid4())
    run_id, cancel_event, err_kind = _try_begin_active_run(thread_id, consume_daily_quota=True)
    if err_kind == "busy" or run_id is None or cancel_event is None:
        if err_kind == "daily_cap":
            daily_cap = get_live_runs_per_day()
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        f"Daily live run limit reached ({daily_cap} per day UTC). "
                        "Try again after UTC midnight or replay a saved run."
                    )
                },
            )
        return JSONResponse(
            status_code=409,
            content={"detail": "A live run is already in progress. Please wait for it to finish."},
        )

    run_meta = {
        "thread_id": thread_id,
        "node_order": [],
        "interrupt_fired": False,
        "pause_kinds": [],
        "pending_interrupt_kind": None,
        "pause_thread_ids": [],
        "resume_thread_ids": [],
        "asked_questions": [],
        "clarification_round": 0,
        "elapsed_seconds": 0.0,
        "counts": {
            "retry_count": 0,
            "fetched_count": 0,
            "unique_count": 0,
            "relevant_count": 0,
        },
    }

    return StreamingResponse(
        _stream_graph_execution(
            payload={
                "request_raw": body.request,
                "approve_plan": bool(body.approve_plan),
                "memory_enabled": is_memory_enabled(),
            },
            thread_id=thread_id,
            run_meta=run_meta,
            run_id=run_id,
            cancel_event=cancel_event,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/runs/resume")
def resume_run(
    body: ResumeRunRequest,
    x_access_code: str | None = Header(default=None, alias="X-Access-Code"),
):
    """Resume a paused clarification thread on its exact thread_id and stream SSE updates."""
    auth_err = _verify_hosted_access_code(x_access_code)
    if auth_err is not None:
        return auth_err

    if is_hosted_demo() and get_live_runs_per_day() <= 0:
        return JSONResponse(
            status_code=429,
            content={
                "detail": (
                    "Daily live run limit reached (0 per day UTC). "
                    "Try again later or replay a saved run."
                )
            },
        )

    with _STATE_LOCK:
        run_meta = _PAUSED_RUNS.get(body.thread_id)
    if run_meta is None:
        return JSONResponse(
            status_code=404,
            content={"detail": f"No paused clarification run found for thread_id '{body.thread_id}'."},
        )

    expected_kind = str(run_meta.get("pending_interrupt_kind") or "clarification")
    resume_val, shape_err = _validate_resume_payload(expected_kind, body)
    if shape_err is not None:
        return JSONResponse(status_code=400, content={"detail": shape_err})

    run_id, cancel_event, err_kind = _try_begin_active_run(body.thread_id, consume_daily_quota=False)
    if err_kind is not None or run_id is None or cancel_event is None:
        return JSONResponse(
            status_code=409,
            content={"detail": "A live run is already in progress. Please wait for it to finish."},
        )

    run_meta["pending_interrupt_kind"] = None
    run_meta["resume_thread_ids"].append(body.thread_id)

    return StreamingResponse(
        _stream_graph_execution(
            payload=Command(resume=resume_val),
            thread_id=body.thread_id,
            run_meta=run_meta,
            run_id=run_id,
            cancel_event=cancel_event,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/runs/stop")
def stop_run(
    body: StopRunRequest | None = Body(default=None),
    x_access_code: str | None = Header(default=None, alias="X-Access-Code"),
):
    """Signal the currently streaming run (or paused thread) to stop cleanly."""
    auth_err = _verify_hosted_access_code(x_access_code)
    if auth_err is not None:
        return auth_err
    requested_thread = body.thread_id if body else None
    stopped_active = False
    cleared_paused = False

    with _STATE_LOCK:
        if _ACTIVE_CANCEL_EVENT is not None and (
            requested_thread is None or requested_thread == _ACTIVE_THREAD_ID
        ):
            _ACTIVE_CANCEL_EVENT.set()
            stopped_active = True
        if requested_thread and requested_thread in _PAUSED_RUNS:
            _PAUSED_RUNS.pop(requested_thread, None)
            cleared_paused = True

    if stopped_active or cleared_paused:
        return {
            "status": "stopping",
            "message": "Stop requested. Any in-flight API call cannot be aborted immediately.",
        }
    return {
        "status": "idle",
        "message": "No active run to stop.",
    }
