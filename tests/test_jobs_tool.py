"""Offline unit tests for app/tools/jobs_api.py (mocked HTTP, no real API calls)."""

from __future__ import annotations

import httpx
import pytest

import app.tools.jobs_api as jobs_api
from app.config import AdzunaSettings


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


@pytest.fixture(autouse=True)
def _mock_adzuna_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs_api, "CACHE_DIR", tmp_path / "adzuna_cache")
    monkeypatch.setattr(jobs_api, "DEMO_CACHE_DIR", tmp_path / "demo_cache")
    monkeypatch.setenv("ADZUNA_CACHE", "true")
    monkeypatch.setenv("ADZUNA_CACHE_TTL_HOURS", "24")
    monkeypatch.setattr(
        jobs_api,
        "load_adzuna_settings",
        lambda: AdzunaSettings(
            adzuna_app_id="test-app-id",
            adzuna_app_key="test-app-key",
            adzuna_default_country="in",
        ),
    )
    monkeypatch.setattr(jobs_api.time, "sleep", lambda _s: None)


def test_search_jobs_success_parsing(monkeypatch):
    captured = {}

    def _fake_get(url, params=None, timeout=None):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return _FakeResponse(
            200,
            {
                "count": 42,
                "results": [
                    {
                        "id": "101",
                        "title": "Data Analyst",
                        "company": {"display_name": "Acme Corp"},
                        "location": {"display_name": "Bangalore, Karnataka"},
                        "salary_min": 800000,
                        "salary_max": 1200000,
                        "salary_is_predicted": "0",
                        "created": "2026-12-01T10:00:00Z",
                        "description": "Analyze business metrics.",
                        "redirect_url": "https://adzuna.example/101",
                        "extra_field": "kept-in-raw",
                    }
                ],
            },
        )

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_get)
    result = jobs_api.search_jobs.invoke(
        {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1}
    )

    assert captured["url"] == "https://api.adzuna.com/v1/api/jobs/in/search/1"
    assert captured["timeout"] == 20.0
    assert result["ok"] is True
    assert result["total_count"] == 42
    assert result["returned_count"] == 1
    assert result["skipped_malformed"] == 0
    posting = result["postings"][0]
    assert posting["id"] == "101"
    assert posting["title"] == "Data Analyst"
    assert posting["company"] == "Acme Corp"
    assert posting["location"] == "Bangalore, Karnataka"
    assert posting["salary_min"] == 800000
    assert posting["salary_max"] == 1200000
    assert posting["salary_is_predicted"] == "0"
    assert posting["redirect_url"] == "https://adzuna.example/101"
    assert posting["raw"]["extra_field"] == "kept-in-raw"


def test_search_jobs_pagination(monkeypatch):
    seen_urls: list[str] = []

    def _fake_get(url, params=None, timeout=None):
        seen_urls.append(url)
        return _FakeResponse(
            200,
            {
                "count": 80,
                "results": [
                    {"id": "201", "title": "Data Analyst II", "redirect_url": "https://adzuna.example/201"}
                ],
            },
        )

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_get)
    result = jobs_api.search_jobs.invoke(
        {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 2, "results_per_page": 25}
    )

    assert seen_urls == ["https://api.adzuna.com/v1/api/jobs/in/search/2"]
    assert result["ok"] is True
    assert result["page"] == 2
    assert result["returned_count"] == 1


def test_search_jobs_empty_results(monkeypatch):
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda url, params=None, timeout=None: _FakeResponse(200, {"count": 0, "results": []}),
    )

    result = jobs_api.search_jobs.invoke({"what": "Unicorn Role", "where": "Bangalore", "country": "in"})
    assert result["ok"] is True
    assert result["total_count"] == 0
    assert result["postings"] == []


def test_search_jobs_429_then_success(monkeypatch):
    calls = {"n": 0}
    sleeps: list[float] = []
    monkeypatch.setattr(jobs_api.time, "sleep", lambda s: sleeps.append(s))

    def _fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResponse(429, text="rate limited")
        return _FakeResponse(200, {"count": 1, "results": [{"id": "301", "title": "Analyst"}]})

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_get)
    result = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Pune", "country": "in"})

    assert calls["n"] == 2
    assert sleeps == [1.0]
    assert result["ok"] is True
    assert result["returned_count"] == 1


def test_search_jobs_timeout(monkeypatch):
    calls = {"n": 0}

    def _fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_get)
    result = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Pune", "country": "in"})

    assert calls["n"] == 3
    assert result["ok"] is False
    assert "timed out" in result["error"].lower()
    assert result["postings"] == []


def test_search_jobs_malformed_record_skipped(monkeypatch):
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda url, params=None, timeout=None: _FakeResponse(
            200,
            {
                "count": 3,
                "results": [
                    "not-a-dict",
                    {"id": "bad-no-title"},
                    {"id": "401", "title": "Valid Analyst"},
                ],
            },
        ),
    )

    result = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Pune", "country": "in"})
    assert result["ok"] is True
    assert result["skipped_malformed"] == 2
    assert result["returned_count"] == 1
    assert result["postings"][0]["id"] == "401"


def test_search_jobs_missing_salary_kept_as_none(monkeypatch):
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda url, params=None, timeout=None: _FakeResponse(
            200,
            {
                "count": 1,
                "results": [
                    {
                        "id": "501",
                        "title": "Data Analyst",
                        "company": {"display_name": "NoSalary Inc"},
                        "location": {"display_name": "Pune"},
                        "salary_is_predicted": "0",
                    }
                ],
            },
        ),
    )

    result = jobs_api.search_jobs.invoke({"what": "Data Analyst", "where": "Pune", "country": "in"})
    assert result["ok"] is True
    posting = result["postings"][0]
    assert posting["salary_min"] is None
    assert posting["salary_max"] is None


def test_search_jobs_non_json_response_logs_run_note_and_never_crashes(monkeypatch):
    """Non-JSON HTTP 200 body returns clean error, empty postings, and logs failure in run_notes."""
    import app.graph.nodes as graph_nodes
    from langchain_core.messages import AIMessage

    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda url, params=None, timeout=None: _FakeResponse(200, payload=None, text="<html>Gateway Error</html>"),
    )

    direct = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Pune", "country": "in"})
    assert direct["ok"] is False
    assert "invalid json" in direct["error"].lower()
    assert direct["postings"] == []

    class _NoToolsLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _msgs):
            return AIMessage(content="", tool_calls=[])

    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _NoToolsLLM())
    out = graph_nodes.fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Pune",
            "search_plan": {
                "country": "in",
                "title_variants": ["Data Analyst", "BI Analyst", "SQL Analyst"],
                "location": "Pune",
                "target_postings": 30,
            },
        }
    )
    assert out["fetched_count"] == 0
    assert out["postings"] == []
    assert any("invalid json" in n.lower() or "error" in n.lower() for n in out["run_notes"])


def test_search_jobs_5xx_exhausts_retries_logs_run_note_and_never_crashes(monkeypatch):
    """HTTP 5xx retries 3 times with backoff, returns clean error, and logs failure in run_notes."""
    import app.graph.nodes as graph_nodes
    from langchain_core.messages import AIMessage

    calls = {"n": 0}
    sleeps: list[float] = []
    monkeypatch.setattr(jobs_api.time, "sleep", lambda s: sleeps.append(s))

    def _fake_503(url, params=None, timeout=None):
        calls["n"] += 1
        return _FakeResponse(503, text="service unavailable")

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_503)

    direct = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Pune", "country": "in"})
    assert calls["n"] == 3
    assert sleeps == [1.0, 2.0]
    assert direct["ok"] is False
    assert "503" in direct["error"]
    assert direct["postings"] == []

    class _NoToolsLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _msgs):
            return AIMessage(content="", tool_calls=[])

    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _NoToolsLLM())
    out = graph_nodes.fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Pune",
            "search_plan": {
                "country": "in",
                "title_variants": ["Data Analyst", "BI Analyst", "SQL Analyst"],
                "location": "Pune",
                "target_postings": 30,
            },
        }
    )
    assert out["fetched_count"] == 0
    assert any("503" in n for n in out["run_notes"])


def test_search_jobs_cache_hit_skips_http_and_logs_run_note(monkeypatch):
    """Second identical call returns cached real response with no HTTP request and logs fetched_at."""
    import app.graph.nodes as graph_nodes
    from langchain_core.messages import AIMessage

    calls = {"n": 0}

    def _fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        return _FakeResponse(
            200,
            {
                "count": 10,
                "results": [
                    {"id": "c-1", "title": "Data Analyst", "company": {"display_name": "CacheCo"}}
                ],
            },
        )

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_get)

    first = jobs_api.search_jobs.invoke(
        {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 25}
    )
    second = jobs_api.search_jobs.invoke(
        {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 25}
    )

    assert calls["n"] == 1
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["fetched_at"] == first["fetched_at"]
    assert second["postings"][0]["id"] == "c-1"

    class _NoToolsLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _msgs):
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
    assert calls["n"] == 1
    cached_notes = [n for n in out["run_notes"] if "[CACHED" in n]
    assert len(cached_notes) == 1
    assert first["fetched_at"] in cached_notes[0]
    assert "not fresh" in cached_notes[0]


def test_search_jobs_expired_cache_refetches(monkeypatch):
    """Expired cache entry triggers a fresh HTTP request and updates the cache."""
    import json
    from datetime import datetime, timedelta, timezone

    calls = {"n": 0}

    def _fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        return _FakeResponse(
            200,
            {
                "count": 1,
                "results": [{"id": f"exp-{calls['n']}", "title": "Data Analyst"}],
            },
        )

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_get)
    monkeypatch.setenv("ADZUNA_CACHE_TTL_HOURS", "1")

    first = jobs_api.search_jobs.invoke({"what": "Data Analyst", "where": "Pune", "country": "in"})
    assert calls["n"] == 1
    assert first["postings"][0]["id"] == "exp-1"

    # Backdate the stored fetched_at by 2 hours so TTL=1h is expired.
    cache_files = list(jobs_api.CACHE_DIR.glob("*.json"))
    assert len(cache_files) == 1
    blob = json.loads(cache_files[0].read_text(encoding="utf-8"))
    blob["fetched_at"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    cache_files[0].write_text(json.dumps(blob), encoding="utf-8")

    second = jobs_api.search_jobs.invoke({"what": "Data Analyst", "where": "Pune", "country": "in"})
    assert calls["n"] == 2
    assert second["cached"] is False
    assert second["postings"][0]["id"] == "exp-2"


def test_search_jobs_errors_are_not_cached(monkeypatch):
    """HTTP errors, timeouts, invalid JSON, and empty results never create cache entries."""
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda url, params=None, timeout=None: _FakeResponse(500, text="server error"),
    )
    err_500 = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Pune", "country": "in"})
    assert err_500["ok"] is False

    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda url, params=None, timeout=None: _FakeResponse(200, payload=None, text="bad json"),
    )
    err_json = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Mumbai", "country": "in"})
    assert err_json["ok"] is False

    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda url, params=None, timeout=None: _FakeResponse(200, {"count": 0, "results": []}),
    )
    empty = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Delhi", "country": "in"})
    assert empty["ok"] is True
    assert empty["postings"] == []

    assert list(jobs_api.CACHE_DIR.glob("*.json")) == [] if jobs_api.CACHE_DIR.exists() else True


def test_search_jobs_cache_disabled_via_env(monkeypatch):
    """ADZUNA_CACHE=false bypasses reads and writes so every call invokes HTTP."""
    monkeypatch.setenv("ADZUNA_CACHE", "false")
    calls = {"n": 0}

    def _fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        return _FakeResponse(200, {"count": 1, "results": [{"id": f"nc-{calls['n']}", "title": "Analyst"}]})

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_get)

    first = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Pune", "country": "in"})
    second = jobs_api.search_jobs.invoke({"what": "Analyst", "where": "Pune", "country": "in"})

    assert calls["n"] == 2
    assert first["cached"] is False
    assert second["cached"] is False
    assert not jobs_api.CACHE_DIR.exists() or list(jobs_api.CACHE_DIR.glob("*.json")) == []
