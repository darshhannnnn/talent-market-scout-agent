"""FastAPI server providing SSE streaming runs, HITL resume, sample replay, and static UI."""

from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from app.config import COUNTRY_CURRENCY_MAP
from app.graph.nodes import _format_brief_markdown
from app.graph.workflow import build_graph
from app.schemas.market_brief import MarketBrief
from app.services.demand_analysis import analyze_demand
from app.services.salary_analysis import analyze_salaries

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

_CHECKPOINTER = MemorySaver()
_WEB_GRAPH = build_graph(checkpointer=_CHECKPOINTER)

_ACTIVE_RUN_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_PAUSED_RUNS: dict[str, dict[str, Any]] = {}


def get_web_graph():
    """Return the shared MemorySaver-backed compiled LangGraph instance."""
    return _WEB_GRAPH


def reset_web_runtime() -> None:
    """Reset in-process checkpointer and paused-run registry (used in isolated tests)."""
    global _CHECKPOINTER, _WEB_GRAPH
    with _STATE_LOCK:
        _CHECKPOINTER = MemorySaver()
        _WEB_GRAPH = build_graph(checkpointer=_CHECKPOINTER)
        _PAUSED_RUNS.clear()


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
    for env_key in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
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


def _extract_interrupt_questions(update: dict[str, Any]) -> list[str]:
    interrupt_obj = update["__interrupt__"][0]
    payload = interrupt_obj.value if hasattr(interrupt_obj, "value") else interrupt_obj
    if isinstance(payload, dict):
        return [str(q) for q in payload.get("questions", [])]
    return [str(payload)]


def _country_from_currency(currency: str | None) -> str:
    cur = (currency or "").strip().upper()
    for code, curr_code in COUNTRY_CURRENCY_MAP.items():
        if curr_code == cur:
            return code
    return "in"


class StartRunRequest(BaseModel):
    """Validated request body for starting a live scout run."""

    request: str = Field(description="Job role and location search query.")

    @field_validator("request")
    @classmethod
    def _validate_request(cls, value: str) -> str:
        return _sanitize_text(value, max_len=MAX_REQUEST_CHARS, field_name="request")


class ResumeRunRequest(BaseModel):
    """Validated request body for resuming a paused clarification thread."""

    thread_id: str = Field(description="UUID thread_id returned by an interrupt event.")
    answers: list[str] = Field(min_length=1, max_length=5)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        cleaned = (value or "").strip()
        try:
            uuid.UUID(cleaned)
        except ValueError as exc:
            raise ValueError("thread_id must be a valid UUID.") from exc
        return cleaned

    @field_validator("answers")
    @classmethod
    def _validate_answers(cls, values: list[str]) -> list[str]:
        cleaned_list: list[str] = []
        for idx, ans in enumerate(values, start=1):
            cleaned_list.append(
                _sanitize_text(ans, max_len=MAX_ANSWER_CHARS, field_name=f"answer[{idx}]")
            )
        return cleaned_list


def _stream_graph_execution(
    *,
    payload: Any,
    thread_id: str,
    run_meta: dict[str, Any],
) -> Iterator[str]:
    """Execute one graph pass on a worker thread, yielding SSE events cleanly with timeout."""
    graph = get_web_graph()
    config = {"configurable": {"thread_id": thread_id}}
    event_q: queue.Queue[tuple[str, Any]] = queue.Queue()

    def _worker() -> None:
        try:
            for update in graph.stream(payload, config=config, stream_mode="updates"):
                event_q.put(("update", update))
            event_q.put(("stream_end", None))
        except Exception as exc:
            event_q.put(("exc", exc))

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    started_at = time.monotonic()
    interrupted_questions: list[str] | None = None

    try:
        while True:
            elapsed = time.monotonic() - started_at
            remaining = RUN_TIMEOUT_SECONDS - elapsed
            if remaining <= 0:
                yield _format_sse(
                    {
                        "type": "error",
                        "message": f"Run timed out after {int(RUN_TIMEOUT_SECONDS)}s.",
                    }
                )
                return

            try:
                kind, item = event_q.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                continue

            if kind == "exc":
                exc = item
                safe_msg = _scrub_secrets(f"{type(exc).__name__}: {exc}")[:240]
                yield _format_sse({"type": "error", "message": safe_msg})
                return

            if kind == "stream_end":
                break

            update: dict[str, Any] = item
            for node_name, node_payload in update.items():
                if node_name == "__interrupt__":
                    continue
                run_meta["node_order"].append(node_name)
                new_notes: list[str] = []
                if isinstance(node_payload, dict):
                    for stat_key in ("retry_count", "fetched_count", "unique_count", "relevant_count"):
                        if stat_key in node_payload and node_payload[stat_key] is not None:
                            run_meta["counts"][stat_key] = int(node_payload[stat_key])
                    raw_notes = node_payload.get("run_notes") or []
                    if isinstance(raw_notes, list):
                        new_notes = [_scrub_secrets(str(n)) for n in raw_notes]

                yield _format_sse(
                    {
                        "type": "node",
                        "node": node_name,
                        "summary": new_notes,
                        "counts": dict(run_meta["counts"]),
                    }
                )

            if "__interrupt__" in update:
                run_meta["interrupt_fired"] = True
                if thread_id not in run_meta["pause_thread_ids"]:
                    run_meta["pause_thread_ids"].append(thread_id)
                interrupted_questions = _extract_interrupt_questions(update)
                break

        if interrupted_questions is not None:
            run_meta["clarification_round"] = int(run_meta.get("clarification_round", 0)) + 1
            run_meta["asked_questions"].extend(interrupted_questions)
            with _STATE_LOCK:
                _PAUSED_RUNS[thread_id] = run_meta
            yield _format_sse(
                {
                    "type": "interrupt",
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
            "thread_id": thread_id,
            "pause_thread_id": (
                run_meta["pause_thread_ids"][0] if run_meta["pause_thread_ids"] else None
            ),
            "resume_thread_id": (
                run_meta["resume_thread_ids"][-1] if run_meta["resume_thread_ids"] else None
            ),
            "pause_thread_ids": list(run_meta["pause_thread_ids"]),
            "resume_thread_ids": list(run_meta["resume_thread_ids"]),
            "retry_count": int(final_state.get("retry_count") or run_meta["counts"]["retry_count"]),
            "fetched_count": int(final_state.get("fetched_count") or run_meta["counts"]["fetched_count"]),
            "unique_count": int(final_state.get("unique_count") or run_meta["counts"]["unique_count"]),
            "relevant_count": int(final_state.get("relevant_count") or run_meta["counts"]["relevant_count"]),
        }

        analysis = dict(final_state.get("analysis") or {})
        analysis_summary = {
            "demand": analysis.get("demand") or {},
            "compensation": analysis.get("compensation") or {},
            "skills": analysis.get("skills") or {},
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
                    "full_run_notes": final_state.get("run_notes") or [],
                }
            )
        )
    finally:
        if interrupted_questions is None:
            with _STATE_LOCK:
                _PAUSED_RUNS.pop(thread_id, None)
        _ACTIVE_RUN_LOCK.release()


def _parse_sample_top_skills(
    transcript_text: str, brief_data: dict[str, Any]
) -> list[dict[str, Any]]:
    """Extract top skills with counts/pcts from saved transcript.txt or brief recommendations."""
    skills: list[dict[str, Any]] = []
    match = re.search(
        r"Top 10 skills:\n((?:\s+\d+\.\s+.+\n)+)",
        transcript_text or "",
    )
    if match:
        for line in match.group(1).splitlines():
            row_m = re.match(r"^\s*\d+\.\s+(.+?):\s+(\d+)\s+\(([\d.]+)%\)\s*$", line)
            if row_m:
                skills.append(
                    {
                        "skill": row_m.group(1).strip(),
                        "count": int(row_m.group(2)),
                        "pct": float(row_m.group(3)),
                    }
                )
    if skills:
        return skills

    top_names = brief_data.get("recommendations", {}).get("top_skills") or []
    return [{"skill": s, "count": 0, "pct": 0.0} for s in top_names]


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
    sample_names = [
        p.name
        for p in sorted(SAMPLES_DIR.iterdir())
        if p.is_dir() and (p / "brief.json").exists()
    ] if SAMPLES_DIR.exists() else []
    return {
        "status": "ok",
        "active_run": _ACTIVE_RUN_LOCK.locked(),
        "samples_available": sample_names,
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
                        "relevant_count": int(trace_data.get("relevant_count") or 0),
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
    transcript_text = (
        (sample_dir / "transcript.txt").read_text(encoding="utf-8")
        if (sample_dir / "transcript.txt").exists()
        else ""
    )
    req_text = (
        (sample_dir / "input.txt").read_text(encoding="utf-8").strip()
        if (sample_dir / "input.txt").exists()
        else brief_data.get("run_notes", {}).get("original_request", "")
    )

    # Recompute deterministic demand & salary details from saved postings.json for rich charts.
    postings_file = sample_dir / "postings.json"
    analysis_summary: dict[str, Any] = {}
    if postings_file.exists():
        postings = json.loads(postings_file.read_text(encoding="utf-8"))
        gen_dt = datetime.fromisoformat(brief_data["generated_at"])
        currency = brief_data.get("recommendations", {}).get("salary_band", {}).get("currency")
        country = _country_from_currency(currency)
        demand = analyze_demand(postings, reference_date=gen_dt)
        comp = analyze_salaries(postings, country=country)
        analysis_summary = {
            "demand": demand,
            "compensation": comp,
            "skills": {"skills": _parse_sample_top_skills(transcript_text, brief_data)},
        }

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
        "full_run_notes": run_notes_lines,
    }


@app.post("/api/runs/start")
def start_run(body: StartRunRequest):
    """Start a new graph run and stream SSE updates until completion or clarification interrupt."""
    if not _ACTIVE_RUN_LOCK.acquire(blocking=False):
        return JSONResponse(
            status_code=409,
            content={"detail": "A live run is already in progress. Please wait for it to finish."},
        )

    thread_id = str(uuid.uuid4())
    run_meta = {
        "thread_id": thread_id,
        "node_order": [],
        "interrupt_fired": False,
        "pause_thread_ids": [],
        "resume_thread_ids": [],
        "asked_questions": [],
        "clarification_round": 0,
        "counts": {
            "retry_count": 0,
            "fetched_count": 0,
            "unique_count": 0,
            "relevant_count": 0,
        },
    }

    return StreamingResponse(
        _stream_graph_execution(
            payload={"request_raw": body.request},
            thread_id=thread_id,
            run_meta=run_meta,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/runs/resume")
def resume_run(body: ResumeRunRequest):
    """Resume a paused clarification thread on its exact thread_id and stream SSE updates."""
    with _STATE_LOCK:
        run_meta = _PAUSED_RUNS.get(body.thread_id)
    if run_meta is None:
        return JSONResponse(
            status_code=404,
            content={"detail": f"No paused clarification run found for thread_id '{body.thread_id}'."},
        )

    if not _ACTIVE_RUN_LOCK.acquire(blocking=False):
        return JSONResponse(
            status_code=409,
            content={"detail": "A live run is already in progress. Please wait for it to finish."},
        )

    run_meta["resume_thread_ids"].append(body.thread_id)

    return StreamingResponse(
        _stream_graph_execution(
            payload=Command(resume=body.answers),
            thread_id=body.thread_id,
            run_meta=run_meta,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
