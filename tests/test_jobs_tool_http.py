"""Real in-process HTTP server tests for search_jobs and fetch_postings (no httpx mocking)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.messages import AIMessage

import app.graph.nodes as graph_nodes
import app.tools.jobs_api as jobs_api
from app.config import AdzunaSettings


class _NoToolsLLM:
    def bind_tools(self, _tools):
        class _Runner:
            def invoke(self, _messages):
                return AIMessage(content="", tool_calls=[])

        return _Runner()


def _start_test_server(handler_fn):
    """Spin up a local ThreadingHTTPServer bound to 127.0.0.1:0 in a background daemon thread."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            status, body, delay = handler_fn(self.path)
            if delay > 0:
                # Use Event.wait instead of time.sleep so monkeypatching jobs_api.time.sleep doesn't skip delay.
                threading.Event().wait(delay)
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                raw = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                # Expected when client closes socket early on timeout.
                pass

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


@pytest.fixture(autouse=True)
def _isolate_tool_env(monkeypatch, tmp_path):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setattr(jobs_api, "CACHE_DIR", tmp_path / "adzuna_cache")
    monkeypatch.setenv("ADZUNA_CACHE", "false")
    monkeypatch.setattr(jobs_api.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        jobs_api,
        "load_adzuna_settings",
        lambda: AdzunaSettings(
            adzuna_app_id="local-test-id",
            adzuna_app_key="local-test-key",
            adzuna_default_country="in",
        ),
    )


def _fetch_one_variant(monkeypatch) -> dict:
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _NoToolsLLM())
    return graph_nodes.fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "search_plan": {
                "country": "in",
                "title_variants": ["Data Analyst"],
                "location": "Bangalore",
                "target_postings": 25,
            },
        }
    )


def test_real_http_429_then_200(monkeypatch):
    """429 followed by 200 succeeds via real HTTP retry and records success in run_notes."""
    calls = {"n": 0}

    def _handler(_path: str):
        calls["n"] += 1
        if calls["n"] == 1:
            return 429, {"error": "rate limited"}, 0.0
        return (
            200,
            {
                "count": 1,
                "results": [
                    {
                        "id": "http-200-1",
                        "title": "Data Analyst",
                        "company": {"display_name": "LoopbackCo"},
                        "location": {"display_name": "Bangalore"},
                    }
                ],
            },
            0.0,
        )

    server, thread = _start_test_server(_handler)
    try:
        monkeypatch.setenv("ADZUNA_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/api/jobs")
        tool_res = jobs_api.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 25}
        )
        assert tool_res["ok"] is True
        assert tool_res["returned_count"] == 1
        assert calls["n"] == 2

        calls["n"] = 0
        fetch_out = _fetch_one_variant(monkeypatch)
        assert fetch_out["fetched_count"] == 1
        assert any("returned 1/1" in note for note in fetch_out["run_notes"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_http_5xx_exhausts_retries(monkeypatch):
    """Persistent 503 exhausts retries cleanly without raising and records error in run_notes."""
    calls = {"n": 0}

    def _handler(_path: str):
        calls["n"] += 1
        return 503, {"error": "upstream unavailable"}, 0.0

    server, thread = _start_test_server(_handler)
    try:
        monkeypatch.setenv("ADZUNA_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/api/jobs")
        tool_res = jobs_api.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 25}
        )
        assert tool_res["ok"] is False
        assert tool_res["status_code"] == 503
        assert tool_res["postings"] == []
        assert calls["n"] == 3

        fetch_out = _fetch_one_variant(monkeypatch)
        assert fetch_out["fetched_count"] == 0
        assert any("503" in note and "error" in note.lower() for note in fetch_out["run_notes"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_http_slow_response_triggers_timeout(monkeypatch):
    """Server slower than _REQUEST_TIMEOUT_SECONDS returns clean timeout error and logs run_notes."""
    monkeypatch.setattr(jobs_api, "_REQUEST_TIMEOUT_SECONDS", 0.15)
    calls = {"n": 0}

    def _handler(_path: str):
        calls["n"] += 1
        return 200, {"count": 0, "results": []}, 0.4

    server, thread = _start_test_server(_handler)
    try:
        monkeypatch.setenv("ADZUNA_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/api/jobs")
        tool_res = jobs_api.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 25}
        )
        assert tool_res["ok"] is False
        assert "timed out" in tool_res["error"].lower()
        assert tool_res["postings"] == []
        assert calls["n"] == 3

        fetch_out = _fetch_one_variant(monkeypatch)
        assert fetch_out["fetched_count"] == 0
        assert any("timed out" in note.lower() for note in fetch_out["run_notes"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_http_non_json_body(monkeypatch):
    """Non-JSON HTTP 200 response returns clean parse error and logs failure in run_notes."""

    def _handler(_path: str):
        return 200, "<html>502 gateway html</html>", 0.0

    server, thread = _start_test_server(_handler)
    try:
        monkeypatch.setenv("ADZUNA_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/api/jobs")
        tool_res = jobs_api.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 25}
        )
        assert tool_res["ok"] is False
        assert "invalid json" in tool_res["error"].lower()
        assert tool_res["postings"] == []

        fetch_out = _fetch_one_variant(monkeypatch)
        assert fetch_out["fetched_count"] == 0
        assert any("invalid json" in note.lower() for note in fetch_out["run_notes"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_http_empty_results_list(monkeypatch):
    """HTTP 200 with empty results returns clean empty payload and records 0/0 in run_notes."""

    def _handler(_path: str):
        return 200, {"count": 0, "results": []}, 0.0

    server, thread = _start_test_server(_handler)
    try:
        monkeypatch.setenv("ADZUNA_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/api/jobs")
        tool_res = jobs_api.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 25}
        )
        assert tool_res["ok"] is True
        assert tool_res["returned_count"] == 0
        assert tool_res["postings"] == []

        fetch_out = _fetch_one_variant(monkeypatch)
        assert fetch_out["fetched_count"] == 0
        assert any("returned 0/0" in note for note in fetch_out["run_notes"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
