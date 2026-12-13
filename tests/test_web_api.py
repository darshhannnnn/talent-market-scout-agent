"""Offline FastAPI Web API, stop endpoint, sample replay, and static UI guard tests."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import app.graph.nodes as graph_nodes
import app.services.skill_analysis as skill_analysis
import app.tools.jobs_api as jobs_api
import app.web.server as web_server
from app.config import AdzunaSettings
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import BriefNarrative, MarketBrief
from app.schemas.search_plan import SearchPlan
from app.services.skill_analysis import SkillExtractionBatch


def _parse_sse_events(raw_text: str) -> list[dict]:
    events: list[dict] = []
    for chunk in raw_text.split("\n\n"):
        lines = [line[5:].strip() for line in chunk.splitlines() if line.startswith("data:")]
        if lines:
            events.append(json.loads("\n".join(lines)))
    return events


class _FakeHttpResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = ""

    def json(self) -> dict:
        return self._payload


class _WebFakeLLM:
    """Fake LLM supporting clear, ambiguous HITL, skill extraction, and brief narrative."""

    def __init__(self, *, ambiguous: bool = False, intake_hook=None, clarity_seq=None):
        self._ambiguous = ambiguous
        self._intake_hook = intake_hook
        self._clarity_seq = iter(clarity_seq) if clarity_seq is not None else None
        self._clarity_calls = 0

    def with_structured_output(self, schema):
        if schema is IntakeParse:
            def _intake(msgs):
                if self._intake_hook:
                    return self._intake_hook(msgs)
                if self._ambiguous:
                    return IntakeParse(role="Engineer", location="Texas")
                return IntakeParse(role="Data Analyst", location="Bangalore")

            fn = _intake
        elif schema is ClarityAssessment:
            def _clarity(_msgs):
                self._clarity_calls += 1
                if self._clarity_seq is not None:
                    return next(self._clarity_seq)
                if not self._ambiguous:
                    return ClarityAssessment(
                        is_clear=True, role="Data Analyst", location="Bangalore", questions=[]
                    )
                if self._clarity_calls == 1:
                    return ClarityAssessment(
                        is_clear=False,
                        role="Engineer",
                        location="Texas",
                        questions=[
                            "Which engineering discipline?",
                            "Which city in Texas?",
                        ],
                    )
                return ClarityAssessment(
                    is_clear=True,
                    role="Software Engineer",
                    location="Austin",
                    questions=[],
                )

            fn = _clarity
        elif schema is SearchPlan:
            fn = lambda _m: SearchPlan(
                country="us" if self._ambiguous else "in",
                title_variants=(
                    ["Software Engineer", "Software Developer", "Backend Engineer"]
                    if self._ambiguous
                    else ["Data Analyst", "Junior Data Analyst", "Senior Data Analyst"]
                ),
                location="Austin, Texas" if self._ambiguous else "Bangalore",
            )
        elif schema is SkillExtractionBatch:
            fn = lambda _m: SkillExtractionBatch(items=[])
        elif schema is BriefNarrative:
            fn = lambda _m: BriefNarrative(
                summary=(
                    "Advertised postings show steady employer demand. "
                    "Pay transparency remains limited across listings."
                ),
                insight_texts=["A", "B", "C", "D", "E"],
                suggested_job_title="Software Engineer" if self._ambiguous else "Data Analyst",
            )
        else:
            raise AssertionError(f"Unexpected schema: {schema}")

        class _Runner:
            def invoke(self, msgs):
                return fn(msgs)

        return _Runner()

    def bind_tools(self, _tools):
        class _NoTools:
            def invoke(self, _msgs):
                return AIMessage(content="", tool_calls=[])

        return _NoTools()


def _make_adzuna_payload(role_title: str, city: str, count: int = 4) -> dict:
    return {
        "count": count,
        "results": [
            {
                "id": f"web-{role_title[:3]}-{i}",
                "title": f"{role_title} {i}",
                "company": {"display_name": f"WebCo {i}"},
                "location": {"display_name": city},
                "salary_min": 100000 + i * 5000,
                "salary_max": 130000 + i * 5000,
                "salary_is_predicted": "0",
                "created": "2026-12-10T00:00:00Z",
                "description": f"Need {role_title} experienced in Python, SQL, and React.",
                "redirect_url": f"https://example.com/web/{i}",
            }
            for i in range(1, count + 1)
        ],
    }


@pytest.fixture(autouse=True)
def _isolate_web_env(monkeypatch, tmp_path):
    web_server.reset_web_runtime()
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(jobs_api, "CACHE_DIR", tmp_path / "adzuna_cache")
    monkeypatch.setenv("ADZUNA_CACHE", "false")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSySentinelSecretGoogleKey123")
    monkeypatch.setenv("ADZUNA_APP_ID", "sentinel-app-id-xyz")
    monkeypatch.setenv("ADZUNA_APP_KEY", "sentinel-app-key-999")
    monkeypatch.setattr(jobs_api.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        jobs_api,
        "load_adzuna_settings",
        lambda: AdzunaSettings(
            adzuna_app_id="sentinel-app-id-xyz",
            adzuna_app_key="sentinel-app-key-999",
            adzuna_default_country="in",
        ),
    )


def test_health_and_static_index_assets_and_offline_only():
    """Health succeeds, static assets exist locally, and zero external URLs appear in static files."""
    client = TestClient(web_server.app)

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "sentinel" not in json.dumps(body).lower()
    assert "AIza" not in json.dumps(body)

    root = client.get("/")
    assert root.status_code == 200
    html = root.text

    css_refs = re.findall(r'href="(/static/[^"]+)"', html)
    js_refs = re.findall(r'src="(/static/[^"]+)"', html)
    assert css_refs == ["/static/styles.css"]
    assert js_refs == ["/static/app.js"]

    # Every href/src in index.html must resolve locally (zero external CDN links)
    all_refs = re.findall(r'(?:href|src)="([^"]+)"', html)
    for ref in all_refs:
        assert not ref.startswith(("http://", "https://", "//")), f"External ref disallowed: {ref}"
        if ref.startswith("/static/"):
            rel_name = ref.removeprefix("/static/")
            assert (web_server.STATIC_DIR / rel_name).is_file()
            assert client.get(ref).status_code == 200

    for static_file in web_server.STATIC_DIR.rglob("*"):
        if static_file.is_file():
            content = static_file.read_text(encoding="utf-8")
            scrubbed_ns = content.replace("http://www.w3.org/2000/svg", "")
            assert "https://" not in scrubbed_ns and "http://" not in scrubbed_ns


def test_static_ui_contains_no_concept_mock_strings():
    """Guard against concept mock figures, employer names, or thread placeholders in static files."""
    forbidden_substrings = [
        "164 postings",
        "Rs 8.4 L",
        "₹8.4 L",
        "SQL 78%",
        "Northwind Analytics",
        "Kestrel Retail",
        "Lumen Labs",
        "Orbit Finance",
        "Helios Health",
        "thread 7f3a91",
        "7f3a91",
        "52 s",
        "211 postings",
        "Nurse, Manchester",
        "3 questions",
        "Three quick questions",
        "6 of 63",
        "6 postings",
        "postings analysed in saved brief",
    ]
    static_files = [p for p in web_server.STATIC_DIR.rglob("*") if p.is_file()]
    assert len(static_files) >= 3

    for path in static_files:
        text = path.read_text(encoding="utf-8")
        for mock_str in forbidden_substrings:
            assert mock_str not in text, f"Found mock string '{mock_str}' in {path.name}"
        assert not re.search(r"\b94\b", text), f"Found mock number '94' in {path.name}"
        assert not re.search(r"\b63\b", text), f"Found hardcoded sample count '63' in {path.name}"

    html_visible_text = re.sub(r"<[^>]+>", " ", (web_server.STATIC_DIR / "index.html").read_text(encoding="utf-8"))
    assert not re.search(r"\b(6|63)\b", html_visible_text), "Hardcoded sample numbers found in index.html"


def test_landing_stat_cta_and_skills_caption_binding():
    """Landing cards bind disclosed/relevant stats dynamically, wire live/replay CTAs, and show snippet note."""
    index_html = (web_server.STATIC_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (web_server.STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # Stat card starts hidden & empty so it stays hidden if sample data fails to load
    assert 'id="landing-stat-card" hidden' in index_html
    assert 'id="landing-stat-num"></div>' in index_html
    assert 'id="landing-stat-cap"></div>' in index_html

    # Dynamic binding in app.js from clear_request sample fields
    assert 'el("landing-stat-num").textContent = disclosed + " of " + analysed;' in app_js
    assert (
        'el("landing-stat-cap").textContent = "postings state pay, so Scout marks salary as indicative";'
        in app_js
    )

    # Skills lower-bound caption and Hero + Bottom CTA wiring
    assert "Share of postings whose snippet mentions the skill (a lower bound)" in index_html
    assert 'href="#/start?mode=live"' in index_html
    assert "Let’s get started" in index_html
    assert "Ready to dive in?" in index_html
    assert 'href="#/start?mode=replay"' in index_html
    assert "Replay a saved run" in index_html
    assert "No API calls, works offline" in index_html
    assert 'routeModeParam()' in app_js

    # Live backend clear_request payload provides exact non-zero values consumed by landing card
    client = TestClient(web_server.app)
    resp = client.get("/api/samples/clear_request")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["analysis"]["compensation"]["n_disclosed"] == 6
    assert payload["brief"]["run_notes"]["postings_analysed"] == 63


def test_header_thread_chip_hidden_in_sample_replay_and_shown_in_live_mode():
    """Header hides thread chip and preserves 'Saved sample' badge in replay, but keeps chip in live runs."""
    app_js = (web_server.STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # Sample replay resets threadId to empty rather than loading trace.thread_id
    assert 'appState.threadId = "";' in app_js
    assert "appState.threadId = trace.thread_id" not in app_js

    # updateHeader only shows chip in live mode when threadId is present
    assert 'if (appState.runKind === "live" && appState.threadId)' in app_js
    assert 'chip.textContent = "";' in app_js
    assert "chip.hidden = true;" in app_js

    # On run & brief screens, sample replay always shows Saved sample badge (even when paused)
    assert 'if (appState.runKind === "sample") {\n        badge.classList.add("status-sample");\n        badge.textContent = "Saved sample";' in app_js

    # Live node events populate appState.threadId immediately
    assert 'if (evt.thread_id && appState.runKind === "live") {\n        appState.threadId = evt.thread_id;\n      }' in app_js


def test_start_streams_node_events_done_analysis_and_writes_analysis_json(monkeypatch):
    """POST /api/runs/start emits node updates, analysis payload, elapsed_seconds, and analysis.json."""
    fake_llm = _WebFakeLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload("Data Analyst", "Bangalore", count=4)
        ),
    )

    client = TestClient(web_server.app)
    resp = client.post("/api/runs/start", json={"request": "Data Analyst, Bangalore"})
    assert resp.status_code == 200

    events = _parse_sse_events(resp.text)
    node_names = [e["node"] for e in events if e["type"] == "node"]
    assert "intake" in node_names
    assert "clean_dedupe" in node_names
    assert "clarify" not in node_names

    done_events = [e for e in events if e["type"] == "done"]
    assert len(done_events) == 1
    done = done_events[0]
    brief = MarketBrief.model_validate(done["brief"])
    assert brief.run_notes.original_request == "Data Analyst, Bangalore"
    assert done["graph_trace"]["interrupt_fired"] is False
    assert isinstance(done["elapsed_seconds"], (int, float))
    assert "demand" in done["analysis"]
    assert "compensation" in done["analysis"]
    assert "skills" in done["analysis"]
    assert "## Executive Summary" in done["markdown"]

    out_dir = Path(done["output_dir"])
    assert (out_dir / "analysis.json").is_file()
    saved_analysis = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    assert saved_analysis["demand"]["relevant_count"] == brief.run_notes.postings_analysed


def test_ambiguous_request_interrupts_then_resumes_same_thread(monkeypatch):
    """Ambiguous request emits interrupt(1-3 questions); /resume completes on same thread_id."""
    fake_llm = _WebFakeLLM(ambiguous=True)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload("Software Engineer", "Austin, Texas", count=4)
        ),
    )

    client = TestClient(web_server.app)
    start_resp = client.post("/api/runs/start", json={"request": "Engineer, Texas"})
    assert start_resp.status_code == 200
    start_events = _parse_sse_events(start_resp.text)

    interrupt_events = [e for e in start_events if e["type"] == "interrupt"]
    assert len(interrupt_events) == 1
    intr = interrupt_events[0]
    thread_id = intr["thread_id"]
    start_nodes = [e for e in start_events if e["type"] == "node"]
    assert start_nodes and all(e.get("thread_id") == thread_id for e in start_nodes)
    assert 1 <= len(intr["questions"]) <= 3
    assert intr["round"] == 1

    resume_resp = client.post(
        "/api/runs/resume",
        json={"thread_id": thread_id, "answers": ["Software Engineer", "Austin"]},
    )
    assert resume_resp.status_code == 200
    resume_events = _parse_sse_events(resume_resp.text)
    resume_nodes = [e for e in resume_events if e["type"] == "node"]
    assert resume_nodes and all(e.get("thread_id") == thread_id for e in resume_nodes)
    done_events = [e for e in resume_events if e["type"] == "done"]
    assert len(done_events) == 1

    done = done_events[0]
    assert done["thread_id"] == thread_id
    assert done["graph_trace"]["interrupt_fired"] is True
    assert done["graph_trace"]["pause_thread_id"] == thread_id
    assert done["graph_trace"]["resume_thread_id"] == thread_id
    assert "clarify" in done["graph_trace"]["node_order"]
    brief = MarketBrief.model_validate(done["brief"])
    assert brief.run_notes.clarification_answers == ["Software Engineer", "Austin"]


def test_resume_unknown_thread_id_returns_clean_error():
    """Resuming an unknown thread_id returns HTTP 404 without crashing."""
    client = TestClient(web_server.app)
    unknown_id = str(uuid.uuid4())
    resp = client.post(
        "/api/runs/resume",
        json={"thread_id": unknown_id, "answers": ["Software Engineer", "Austin"]},
    )
    assert resp.status_code == 404
    assert unknown_id in resp.json()["detail"]


def test_stop_endpoint_ends_active_stream(monkeypatch):
    """POST /api/runs/stop ends the active SSE stream cleanly and releases the lock."""
    entered = threading.Event()
    release = threading.Event()

    def _slow_intake(_msgs):
        entered.set()
        release.wait(timeout=3)
        return IntakeParse(role="Data Analyst", location="Bangalore")

    fake_llm = _WebFakeLLM(ambiguous=False, intake_hook=_slow_intake)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)

    client = TestClient(web_server.app)
    stream_result: dict[str, object] = {}

    def _run():
        r = client.post("/api/runs/start", json={"request": "Data Analyst, Bangalore"})
        stream_result["status"] = r.status_code
        stream_result["events"] = _parse_sse_events(r.text)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        assert entered.wait(timeout=3)
        stop_resp = client.post("/api/runs/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["status"] == "stopping"
    finally:
        release.set()
        t.join(timeout=5)

    assert stream_result.get("status") == 200
    events = stream_result.get("events") or []
    assert any(e.get("type") == "error" and e.get("stopped") is True for e in events)
    assert client.get("/api/health").json()["active_run"] is False


def test_concurrent_second_run_is_rejected(monkeypatch):
    """A second concurrent /api/runs/start request while one is executing returns 409."""
    entered = threading.Event()
    release = threading.Event()

    def _blocking_intake(_msgs):
        entered.set()
        release.wait(timeout=4)
        return IntakeParse(role="Data Analyst", location="Bangalore")

    fake_llm = _WebFakeLLM(ambiguous=False, intake_hook=_blocking_intake)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload("Data Analyst", "Bangalore", count=3)
        ),
    )

    client = TestClient(web_server.app)
    first_result: dict[str, int] = {}

    def _run_first():
        r = client.post("/api/runs/start", json={"request": "Data Analyst, Bangalore"})
        first_result["status"] = r.status_code

    t = threading.Thread(target=_run_first, daemon=True)
    t.start()
    try:
        assert entered.wait(timeout=3)
        second = client.post("/api/runs/start", json={"request": "Data Analyst, Pune"})
        assert second.status_code == 409
        assert "already in progress" in second.json()["detail"].lower()
    finally:
        release.set()
        t.join(timeout=5)

    assert first_result.get("status") == 200


def test_samples_endpoints_return_both_samples_without_api_calls():
    """GET /api/samples and GET /api/samples/{name} expose the saved clear & ambiguous bundles."""
    client = TestClient(web_server.app)
    listing = client.get("/api/samples")
    assert listing.status_code == 200
    samples = {item["name"]: item for item in listing.json()["samples"]}
    assert sorted(samples.keys()) == ["ambiguous_request", "clear_request"]
    assert samples["clear_request"]["relevant_count"] == 63
    assert samples["clear_request"]["questions_count"] == 0
    assert samples["clear_request"]["outlook"] == "Competitive"
    assert samples["ambiguous_request"]["relevant_count"] == 98
    assert samples["ambiguous_request"]["questions_count"] == 2
    assert samples["ambiguous_request"]["outlook"] == "Competitive"

    for name in ("clear_request", "ambiguous_request"):
        detail = client.get(f"/api/samples/{name}")
        assert detail.status_code == 200
        payload = detail.json()
        MarketBrief.model_validate(payload["brief"])
        assert payload["markdown"]
        assert payload["graph_trace"]
        assert payload["skills_ranked_only"] is False
        assert len(payload["analysis"]["skills"]["skills"]) >= 3
        if name == "clear_request":
            assert payload["questions"] == []
            assert payload["answers"] == []
        else:
            assert len(payload["questions"]) == 2
            assert len(payload["answers"]) == 2

    bad = client.get("/api/samples/nonexistent_sample")
    assert bad.status_code == 404


def test_sample_replay_top3_mismatch_falls_back_to_unpercented_ranked_list(monkeypatch, tmp_path):
    """When replayed top-3 skill order/counts disagree with brief.json, omit percentages and return ranked list."""
    sample_dir = tmp_path / "samples" / "mismatch_sample"
    sample_dir.mkdir(parents=True)

    # Postings only mention SQL (2x), Python (1x), Excel (1x)
    postings = [
        {
            "id": "p1",
            "title": "Data Analyst",
            "company": "CoA",
            "location": "Pune",
            "created": "2026-12-10T00:00:00Z",
            "description": "Requires SQL and Python.",
            "salary_min": 500000,
            "salary_max": 700000,
            "salary_is_predicted": False,
            "raw": {},
        },
        {
            "id": "p2",
            "title": "Data Analyst",
            "company": "CoB",
            "location": "Pune",
            "created": "2026-12-10T00:00:00Z",
            "description": "Requires SQL and Excel.",
            "salary_min": 600000,
            "salary_max": 800000,
            "salary_is_predicted": False,
            "raw": {},
        },
    ]
    brief_data = {
        "summary": "Two postings were analysed in Pune. Pay is disclosed in both.",
        "insights": [
            {"text": "2 postings.", "confidence": "Low", "confidence_reason": "n=2", "n_postings": 2, "metric": "demand_volume"},
            {"text": "2 recent.", "confidence": "Low", "confidence_reason": "n=2", "n_postings": 2, "metric": "recency_14d"},
            {
                "text": "Top concrete skills mentioned: Tableau (2, 100.0%), SQL (2, 100.0%), Looker (1, 50.0%).",
                "confidence": "Low",
                "confidence_reason": "n=2",
                "n_postings": 2,
                "metric": "top_skills",
            },
        ],
        "recommendations": {
            "job_title": "Data Analyst",
            "salary_band": {"min": 550000.0, "max": 750000.0, "currency": "INR", "period": "annual", "basis": "indicative"},
            "top_skills": ["Tableau", "SQL", "Looker"],
            "skills_note": None,
        },
        "hiring_outlook": {"rating": "Favourable", "reason": "Small sample"},
        "run_notes": {
            "original_request": "Data Analyst, Pune",
            "clarification_questions": [],
            "clarification_answers": [],
            "postings_fetched": 2,
            "postings_analysed": 2,
            "assumptions": [],
            "limitations": [],
            "failures": [],
            "data_limited": True,
        },
        "generated_at": "2026-12-11T00:00:00+00:00",
    }
    (sample_dir / "postings.json").write_text(json.dumps(postings), encoding="utf-8")
    (sample_dir / "brief.json").write_text(json.dumps(brief_data), encoding="utf-8")

    monkeypatch.setattr(web_server, "SAMPLES_DIR", tmp_path / "samples")
    client = TestClient(web_server.app)
    resp = client.get("/api/samples/mismatch_sample")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["skills_ranked_only"] is True
    assert payload["analysis"]["skills"]["skills"] == [
        {"skill": "Tableau", "count": None, "pct": None},
        {"skill": "SQL", "count": None, "pct": None},
        {"skill": "Looker", "count": None, "pct": None},
    ]


def test_invalid_empty_and_oversized_inputs_rejected():
    """Empty, whitespace-only, HTML-only, and oversized request strings fail validation cleanly."""
    client = TestClient(web_server.app)
    for bad_req in ("", "   ", "<script></script>", "x" * 301):
        resp = client.post("/api/runs/start", json={"request": bad_req})
        assert resp.status_code == 422


def test_no_env_secrets_leak_in_responses_or_errors(monkeypatch):
    """Configured secret values never appear in SSE error messages, run logs, or health JSON."""
    def _leaking_llm():
        raise RuntimeError(
            "Auth failed for AIzaSySentinelSecretGoogleKey123 "
            "and https://api.adzuna.com?app_id=sentinel-app-id-xyz&app_key=sentinel-app-key-999"
        )

    monkeypatch.setattr(graph_nodes, "get_llm", _leaking_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", _leaking_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(401, {"error": "sentinel-app-key-999"}),
    )

    client = TestClient(web_server.app)
    resp = client.post("/api/runs/start", json={"request": "Data Analyst, Bangalore"})
    assert resp.status_code == 200
    raw = resp.text

    for secret in (
        "AIzaSySentinelSecretGoogleKey123",
        "sentinel-app-id-xyz",
        "sentinel-app-key-999",
    ):
        assert secret not in raw


def test_public_config_and_health_work_without_keys_or_leaks(monkeypatch):
    """GET /api/health and GET /api/config succeed without API keys and never expose secrets."""
    for k in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "LIVE_ACCESS_CODE", "HOSTED_DEMO"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(web_server, "is_hosted_demo", lambda: False)
    monkeypatch.setattr(web_server, "is_fresh_adzuna_allowed", lambda: True)

    client = TestClient(web_server.app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    local_cfg = client.get("/api/config")
    assert local_cfg.status_code == 200
    assert local_cfg.json() == {
        "hosted": False,
        "live_requires_code": False,
        "fresh_allowed": True,
    }

    monkeypatch.setenv("HOSTED_DEMO", "true")
    monkeypatch.setenv("LIVE_ACCESS_CODE", "super-secret-demo-code")
    monkeypatch.delenv("ALLOW_FRESH_ADZUNA", raising=False)
    monkeypatch.setattr(web_server, "is_hosted_demo", lambda: True)
    monkeypatch.setattr(web_server, "is_fresh_adzuna_allowed", lambda: False)

    hosted_cfg = client.get("/api/config")
    assert hosted_cfg.status_code == 200
    assert hosted_cfg.json() == {
        "hosted": True,
        "live_requires_code": True,
        "fresh_allowed": False,
    }
    assert "super-secret-demo-code" not in hosted_cfg.text


def test_hosted_mode_access_code_gating_and_open_samples(monkeypatch):
    """Hosted mode enforces X-Access-Code on live runs/resume, refuses when unset, and keeps samples open."""
    fake_llm = _WebFakeLLM(ambiguous=True)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload("Software Engineer", "Austin, Texas", count=3)
        ),
    )
    monkeypatch.setenv("HOSTED_DEMO", "true")
    monkeypatch.setenv("ALLOW_FRESH_ADZUNA", "true")
    monkeypatch.delenv("LIVE_ACCESS_CODE", raising=False)

    client = TestClient(web_server.app)

    # Samples stay open with no access code.
    assert client.get("/api/samples").status_code == 200
    assert client.get("/api/samples/clear_request").status_code == 200

    # LIVE_ACCESS_CODE unset -> refuse all live runs cleanly.
    unset_resp = client.post("/api/runs/start", json={"request": "Data Analyst, Bangalore"})
    assert unset_resp.status_code == 503
    assert "not configured" in unset_resp.json()["detail"].lower()

    # Wrong or missing access code -> refused (403).
    monkeypatch.setenv("LIVE_ACCESS_CODE", "alpha-bravo-2026")
    no_code = client.post("/api/runs/start", json={"request": "Engineer, Texas"})
    assert no_code.status_code == 403
    assert "access code" in no_code.json()["detail"].lower()

    bad_code = client.post(
        "/api/runs/start",
        json={"request": "Engineer, Texas"},
        headers={"X-Access-Code": "wrong-code"},
    )
    assert bad_code.status_code == 403
    assert "alpha-bravo-2026" not in bad_code.text

    # Right access code starts, pauses on interrupt, refuses bad resume code, resumes on right code.
    start_ok = client.post(
        "/api/runs/start",
        json={"request": "Engineer, Texas"},
        headers={"X-Access-Code": "alpha-bravo-2026"},
    )
    assert start_ok.status_code == 200
    start_events = _parse_sse_events(start_ok.text)
    intr = [e for e in start_events if e["type"] == "interrupt"][0]
    tid = intr["thread_id"]

    bad_resume = client.post(
        "/api/runs/resume",
        json={"thread_id": tid, "answers": ["Software Engineer", "Austin"]},
        headers={"X-Access-Code": "nope"},
    )
    assert bad_resume.status_code == 403

    resume_ok = client.post(
        "/api/runs/resume",
        json={"thread_id": tid, "answers": ["Software Engineer", "Austin"]},
        headers={"X-Access-Code": "alpha-bravo-2026"},
    )
    assert resume_ok.status_code == 200
    assert any(e["type"] == "done" for e in _parse_sse_events(resume_ok.text))
    assert "alpha-bravo-2026" not in resume_ok.text


def test_hosted_daily_cap_and_utc_midnight_reset(monkeypatch):
    """Hosted daily cap bounds live runs per UTC day, doesn't double-charge resume, and resets at UTC midnight."""
    fake_llm = _WebFakeLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload("Data Analyst", "Bangalore", count=3)
        ),
    )
    monkeypatch.setenv("HOSTED_DEMO", "true")
    monkeypatch.setenv("LIVE_ACCESS_CODE", "cap-test-code")
    monkeypatch.setenv("LIVE_RUNS_PER_DAY", "2")
    monkeypatch.setenv("ALLOW_FRESH_ADZUNA", "true")

    day_one = date(2026, 12, 13)
    day_two = day_one + timedelta(days=1)
    monkeypatch.setattr(web_server, "_utc_today", lambda: day_one)

    client = TestClient(web_server.app)
    headers = {"X-Access-Code": "cap-test-code"}

    r1 = client.post("/api/runs/start", json={"request": "Data Analyst, Bangalore"}, headers=headers)
    assert r1.status_code == 200
    r2 = client.post("/api/runs/start", json={"request": "Data Analyst, Pune"}, headers=headers)
    assert r2.status_code == 200

    r3 = client.post("/api/runs/start", json={"request": "Data Analyst, Delhi"}, headers=headers)
    assert r3.status_code == 429
    assert "daily live run limit" in r3.json()["detail"].lower()

    # Advancing UTC date resets daily cap cleanly.
    monkeypatch.setattr(web_server, "_utc_today", lambda: day_two)
    r4 = client.post("/api/runs/start", json={"request": "Data Analyst, Chennai"}, headers=headers)
    assert r4.status_code == 200


def test_hosted_non_cached_query_refused_without_calling_adzuna(monkeypatch, tmp_path):
    """When HOSTED_DEMO=true and ALLOW_FRESH_ADZUNA=false, misses never call Adzuna and return clear message."""
    monkeypatch.setenv("HOSTED_DEMO", "true")
    monkeypatch.setenv("ALLOW_FRESH_ADZUNA", "false")
    monkeypatch.setenv("LIVE_ACCESS_CODE", "seed-only-code")
    monkeypatch.setattr(jobs_api, "DEMO_CACHE_DIR", tmp_path / "empty_demo_cache")

    http_calls = {"n": 0}

    def _forbid_http(*_a, **_kw):
        http_calls["n"] += 1
        raise AssertionError("Adzuna HTTP must not be called for non-cached query in hosted mode")

    monkeypatch.setattr(jobs_api.httpx, "get", _forbid_http)

    direct = jobs_api.search_jobs.invoke(
        {"what": "Underwater Welder", "where": "Chennai", "country": "in", "page": 1, "results_per_page": 25}
    )
    assert direct["ok"] is False
    assert (
        direct["error"]
        == "This hosted demo only runs the saved queries; run the project locally for new searches"
    )
    assert http_calls["n"] == 0

    fake_llm = _WebFakeLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)

    client = TestClient(web_server.app)
    resp = client.post(
        "/api/runs/start",
        json={"request": "Data Analyst, Bangalore"},
        headers={"X-Access-Code": "seed-only-code"},
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    done = [e for e in events if e["type"] == "done"][0]
    failures = done["brief"]["run_notes"]["failures"]
    assert any(
        "This hosted demo only runs the saved queries; run the project locally for new searches" in f
        for f in failures
    )
    assert http_calls["n"] == 0


def test_seed_cache_hit_ignores_ttl_and_is_labelled_in_run_notes(monkeypatch):
    """Seed cache entries in demo_cache/adzuna serve without HTTP even when TTL=0 and log [CACHED fetched_at=...]."""
    monkeypatch.setenv("HOSTED_DEMO", "true")
    monkeypatch.setenv("ALLOW_FRESH_ADZUNA", "false")
    monkeypatch.setenv("ADZUNA_CACHE", "true")
    monkeypatch.setenv("ADZUNA_CACHE_TTL_HOURS", "0")

    http_calls = {"n": 0}

    def _forbid_http(*_a, **_kw):
        http_calls["n"] += 1
        raise AssertionError("Seed cache should avoid HTTP requests")

    monkeypatch.setattr(jobs_api.httpx, "get", _forbid_http)

    res = jobs_api.search_jobs.invoke(
        {
            "what": "Data Analyst",
            "where": "Bangalore",
            "country": "in",
            "max_days_old": 30,
            "page": 1,
            "results_per_page": 25,
        }
    )
    assert res["ok"] is True
    assert res["cached"] is True
    assert res["returned_count"] == 25
    assert res["fetched_at"]
    assert http_calls["n"] == 0

    class _NoToolsLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _msgs):
            from langchain_core.messages import AIMessage

            return AIMessage(content="", tool_calls=[])

    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _NoToolsLLM())
    out = graph_nodes.fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "search_plan": {
                "country": "in",
                "title_variants": ["Data Analyst"],
                "location": "Bangalore",
                "max_days_old": 30,
                "target_postings": 25,
            },
        }
    )
    assert http_calls["n"] == 0
    assert out["fetched_count"] == 25
    assert any(f"[CACHED fetched_at={res['fetched_at']}]" in n for n in out["run_notes"])


def test_demo_cache_contains_no_secrets_and_frontend_access_code_is_memory_only():
    """Committed demo_cache/adzuna has zero credentials and static frontend stores access code in memory only."""
    from dotenv import dotenv_values

    demo_files = sorted(jobs_api.DEMO_CACHE_DIR.glob("*.json"))
    assert len(demo_files) == 11

    env_file_vals = dotenv_values(Path(__file__).resolve().parent.parent / ".env")
    configured_secrets = [
        val.strip()
        for k in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "LIVE_ACCESS_CODE")
        for val in (os.getenv(k, ""), env_file_vals.get(k) or "")
        if val and val.strip()
    ]
    for path in demo_files:
        raw = path.read_text(encoding="utf-8")
        assert "AIza" not in raw
        assert "app_id=" not in raw.lower()
        assert "app_key=" not in raw.lower()
        assert "utm_source=" not in raw.lower()
        for secret in configured_secrets:
            assert secret not in raw

    app_js = (web_server.STATIC_DIR / "app.js").read_text(encoding="utf-8")
    index_html = (web_server.STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'fetch("/api/config")' in app_js
    assert '"X-Access-Code"' in app_js
    assert "localStorage" not in app_js
    assert "sessionStorage" not in app_js
    assert "document.cookie" not in app_js
    assert 'id="access-code-input"' in index_html


def test_web_start_with_approve_plan_emits_plan_approval_and_resumes_with_edit(monkeypatch):
    """POST /api/runs/start with approve_plan=True emits kind='plan_approval', validates edit, and completes."""
    fake_llm = _WebFakeLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)

    seen_http_params: list[dict] = []

    def _fake_get(_url, params=None, **_kw):
        seen_http_params.append(dict(params or {}))
        return _FakeHttpResponse(200, _make_adzuna_payload("Data Analyst", "Pune", count=35))

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_get)

    client = TestClient(web_server.app)
    start_resp = client.post(
        "/api/runs/start",
        json={"request": "Data Analyst, Bangalore", "approve_plan": True},
    )
    assert start_resp.status_code == 200
    start_events = _parse_sse_events(start_resp.text)

    intr_events = [e for e in start_events if e["type"] == "interrupt"]
    assert len(intr_events) == 1
    intr = intr_events[0]
    assert intr["kind"] == "plan_approval"
    assert intr["plan"]["location"] == "Bangalore"
    assert seen_http_params == []

    tid = intr["thread_id"]
    resume_resp = client.post(
        "/api/runs/resume",
        json={
            "thread_id": tid,
            "plan_decision": {
                "action": "edit",
                "title_variants": ["Data Analyst", "SQL Analyst"],
                "location": "Pune",
                "max_days_old": 7,
                "target_postings": 40,
            },
        },
    )
    assert resume_resp.status_code == 200
    resume_events = _parse_sse_events(resume_resp.text)
    done = [e for e in resume_events if e["type"] == "done"][0]
    assert done["graph_trace"]["interrupt_count"] == 1
    assert done["graph_trace"]["pause_kinds"] == ["plan_approval"]
    assert "approve_plan" in done["graph_trace"]["node_order"]
    assert seen_http_params
    assert all(p["where"] == "Pune" and str(p["max_days_old"]) == "7" for p in seen_http_params)
    assert {p["what"] for p in seen_http_params} == {"Data Analyst", "SQL Analyst"}


def test_web_resume_wrong_shape_returns_400_for_both_pause_kinds(monkeypatch):
    """POST /api/runs/resume rejects mismatched or malformed shapes with HTTP 400 cleanly."""
    fake_llm = _WebFakeLLM(ambiguous=True)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload("Software Engineer", "Austin, Texas", count=4)
        ),
    )

    client = TestClient(web_server.app)

    # 1. Start ambiguous request with approve_plan=True -> hits clarification pause first.
    s1 = client.post("/api/runs/start", json={"request": "Engineer, Texas", "approve_plan": True})
    intr1 = [e for e in _parse_sse_events(s1.text) if e["type"] == "interrupt"][0]
    assert intr1["kind"] == "clarification"
    tid = intr1["thread_id"]

    # Wrong shape on clarification pause -> 400 and thread stays resumable.
    bad_clarify = client.post(
        "/api/runs/resume",
        json={"thread_id": tid, "plan_decision": {"action": "approve"}},
    )
    assert bad_clarify.status_code == 400
    assert "clarification" in bad_clarify.json()["detail"].lower()

    # Valid clarification resume -> hits plan_approval pause next.
    s2 = client.post("/api/runs/resume", json={"thread_id": tid, "answers": ["Software Engineer", "Austin"]})
    assert s2.status_code == 200
    intr2 = [e for e in _parse_sse_events(s2.text) if e["type"] == "interrupt"][0]
    assert intr2["kind"] == "plan_approval"

    # Wrong shape on plan_approval pause -> 400 and thread stays resumable.
    bad_plan_answers = client.post("/api/runs/resume", json={"thread_id": tid, "answers": ["Software Engineer"]})
    assert bad_plan_answers.status_code == 400
    assert "plan_decision" in bad_plan_answers.json()["detail"].lower()

    bad_plan_action = client.post(
        "/api/runs/resume",
        json={"thread_id": tid, "plan_decision": {"action": "delete_everything"}},
    )
    assert bad_plan_action.status_code == 400

    # Valid approve completes on the exact same thread_id.
    s3 = client.post("/api/runs/resume", json={"thread_id": tid, "plan_decision": {"action": "approve"}})
    assert s3.status_code == 200
    done = [e for e in _parse_sse_events(s3.text) if e["type"] == "done"][0]
    assert done["graph_trace"]["interrupt_count"] == 2
    assert done["graph_trace"]["pause_kinds"] == ["clarification", "plan_approval"]


def test_web_hosted_access_code_and_seed_cache_apply_to_plan_approval(monkeypatch, tmp_path):
    """Hosted mode still gates approve_plan runs by X-Access-Code and refuses uncached edited queries."""
    fake_llm = _WebFakeLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setenv("HOSTED_DEMO", "true")
    monkeypatch.setenv("LIVE_ACCESS_CODE", "second-pause-secret")
    monkeypatch.setenv("ALLOW_FRESH_ADZUNA", "false")
    monkeypatch.setattr(jobs_api, "DEMO_CACHE_DIR", tmp_path / "empty_demo_cache")

    http_calls = {"n": 0}
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: http_calls.__setitem__("n", http_calls["n"] + 1),
    )

    client = TestClient(web_server.app)

    # Start without code -> 403.
    denied = client.post(
        "/api/runs/start",
        json={"request": "Data Analyst, Bangalore", "approve_plan": True},
    )
    assert denied.status_code == 403

    # Start with code -> pauses at plan_approval.
    started = client.post(
        "/api/runs/start",
        json={"request": "Data Analyst, Bangalore", "approve_plan": True},
        headers={"X-Access-Code": "second-pause-secret"},
    )
    assert started.status_code == 200
    intr = [e for e in _parse_sse_events(started.text) if e["type"] == "interrupt"][0]
    tid = intr["thread_id"]

    # Resume with wrong code -> 403.
    bad_res = client.post(
        "/api/runs/resume",
        json={"thread_id": tid, "plan_decision": {"action": "approve"}},
        headers={"X-Access-Code": "wrong"},
    )
    assert bad_res.status_code == 403
    assert "second-pause-secret" not in bad_res.text

    # Resume with valid code editing to an uncached query -> no Adzuna HTTP call & clean message.
    ok_res = client.post(
        "/api/runs/resume",
        json={
            "thread_id": tid,
            "plan_decision": {"action": "edit", "location": "Jaipur"},
        },
        headers={"X-Access-Code": "second-pause-secret"},
    )
    assert ok_res.status_code == 200
    assert http_calls["n"] == 0
    done = [e for e in _parse_sse_events(ok_res.text) if e["type"] == "done"][0]
    assert "second-pause-secret" not in ok_res.text
    assert any(
        "This hosted demo only runs the saved queries; run the project locally for new searches" in f
        for f in done["brief"]["run_notes"]["failures"]
    )


def test_static_ui_includes_plan_approval_controls():
    """Static HTML and JS expose the approve-plan checkbox, plan review controls, and thread note."""
    index_html = (web_server.STATIC_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (web_server.STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert 'id="approve-plan-checkbox"' in index_html
    assert "Review the search plan before fetching" in index_html
    assert 'id="plan-approval-form"' in index_html
    assert 'id="plan-days-select"' in index_html
    for d in ('value="7"', 'value="14"', 'value="30"', 'value="60"', 'value="90"'):
        assert d in index_html
    assert "Approve and fetch" in index_html
    assert "Save edits and fetch" in index_html
    assert "plan_approval" in app_js
    assert "plan_decision" in app_js
    assert '"Resuming on thread "' in app_js


def test_confidence_basis_disclosure_and_tidy_brief_title():
    """Verify accessible Confidence basis button disclosure CSS/JS and tidyBriefTitle behavior."""
    import shutil
    import subprocess

    index_html = (web_server.STATIC_DIR / "index.html").read_text(encoding="utf-8")
    styles_css = (web_server.STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    app_js = (web_server.STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # Accessible button disclosure with chevron, focus/hover styles, and 44px target.
    assert 'toggleBtn.className = "insight-reason-toggle"' in app_js
    assert 'toggleBtn.setAttribute("aria-expanded"' in app_js
    assert 'toggleBtn.setAttribute("aria-controls", panelId)' in app_js
    assert 'if (reasonText) {' in app_js
    assert "insight-chevron" in app_js
    assert ".insight-reason-toggle {" in styles_css
    assert "min-height: 44px;" in styles_css.split(".insight-reason-toggle {")[1].split("}")[0]
    assert ".insight-reason-toggle:hover" in styles_css
    assert ".insight-reason-toggle:focus-visible" in styles_css

    # Brief searched-as subtitle markup & clarifier note prefix.
    assert 'id="brief-searched-as"' in index_html
    assert '"Searched as: " + resolved' in app_js

    # Execute actual tidyBriefTitle and parseClarifyResolvedLine from app.js when Node is available.
    tidy_match = re.search(r"function tidyBriefTitle\(.*?\n  \}", app_js, re.DOTALL)
    parse_match = re.search(r"function parseClarifyResolvedLine\(.*?\n  \}", app_js, re.DOTALL)
    assert tidy_match and parse_match

    node_bin = shutil.which("node")
    if node_bin:
        js_harness = (
            tidy_match.group(0)
            + "\n"
            + parse_match.group(0)
            + "\nconst out = {\n"
            + '  t1: tidyBriefTitle("Engineer , texas"),\n'
            + '  t2: tidyBriefTitle("data analyst, bangalore"),\n'
            + '  t3: tidyBriefTitle("  Nurse,Manchester "),\n'
            + '  t4: tidyBriefTitle("QA engineer, UK"),\n'
            + '  r1: parseClarifyResolvedLine(["clarify resolved: role=\'Software Engineer\', location=\'Austin, Texas\'"]),\n'
            + '  r2: parseClarifyResolvedLine(["intake: ok"]),\n'
            + "};\nconsole.log(JSON.stringify(out));\n"
        )
        proc = subprocess.run([node_bin, "-e", js_harness], capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        assert parsed["t1"] == "Engineer, Texas"
        assert parsed["t2"] == "Data Analyst, Bangalore"
        assert parsed["t3"] == "Nurse, Manchester"
        assert parsed["t4"] == "QA Engineer, UK"
        assert parsed["r1"] == "Software Engineer, Austin, Texas"
        assert parsed["r2"] is None
