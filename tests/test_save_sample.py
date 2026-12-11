"""Offline tests for `app.main --save-sample` artifact and graph_trace output."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

import app.graph.nodes as graph_nodes
import app.main as app_main
import app.services.skill_analysis as skill_analysis
import app.tools.jobs_api as jobs_api
from app.config import AdzunaSettings
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import BriefNarrative
from app.schemas.search_plan import SearchPlan
from app.services.skill_analysis import SkillExtractionBatch


EXPECTED_SAMPLE_FILES = {
    "input.txt",
    "questions.json",
    "answers.json",
    "brief.json",
    "brief.md",
    "run_notes.md",
    "postings.json",
    "transcript.txt",
    "graph_trace.json",
}


class _FakeHttpResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = ""

    def json(self) -> dict:
        return self._payload


class _FakeSampleLLM:
    """Deterministic fake LLM supporting intake, clarity (clear or ambiguous), plan, skills, and brief."""

    def __init__(self, *, ambiguous: bool = False):
        self._ambiguous = ambiguous
        self._clarity_calls = 0

    def with_structured_output(self, schema):
        if schema is IntakeParse:
            fn = (
                (lambda _m: IntakeParse(role="Engineer", location="Texas"))
                if self._ambiguous
                else (lambda _m: IntakeParse(role="Data Analyst", location="Bangalore"))
            )
        elif schema is ClarityAssessment:
            def _clarity(_m):
                self._clarity_calls += 1
                if not self._ambiguous:
                    return ClarityAssessment(
                        is_clear=True,
                        role="Data Analyst",
                        location="Bangalore",
                        questions=[],
                    )
                if self._clarity_calls == 1:
                    return ClarityAssessment(
                        is_clear=False,
                        role="Engineer",
                        location="Texas",
                        questions=[
                            "Which engineering discipline (e.g., Software, Data, Mechanical)?",
                            "Which city in Texas (e.g., Austin, Dallas, Houston)?",
                        ],
                    )
                return ClarityAssessment(
                    is_clear=True,
                    role="Software Engineer",
                    location="Austin",
                    work_mode="remote",
                    questions=[],
                )

            fn = _clarity
        elif schema is SearchPlan:
            fn = (
                (
                    lambda _m: SearchPlan(
                        country="us",
                        title_variants=["Software Engineer", "Backend Engineer", "Full Stack Engineer"],
                        location="Austin",
                    )
                )
                if self._ambiguous
                else (
                    lambda _m: SearchPlan(
                        country="in",
                        title_variants=["Data Analyst", "BI Analyst", "SQL Analyst"],
                        location="Bangalore",
                    )
                )
            )
        elif schema is SkillExtractionBatch:
            fn = lambda _m: SkillExtractionBatch(items=[])
        elif schema is BriefNarrative:
            fn = lambda _m: BriefNarrative(
                summary="Advertised postings highlight steady demand. Pay transparency remains limited.",
                insight_texts=[f"Insight {idx}" for idx in range(1, 6)],
                suggested_job_title="Software Engineer" if self._ambiguous else "Data Analyst",
            )
        else:
            raise AssertionError(f"Unexpected structured schema: {schema}")

        class _Runner:
            def invoke(self, msgs):
                return fn(msgs)

        return _Runner()

    def bind_tools(self, _tools):
        class _NoTools:
            def invoke(self, _msgs):
                return AIMessage(content="", tool_calls=[])

        return _NoTools()


def _make_adzuna_payload(*, role_title: str, city: str, count: int = 3) -> dict:
    return {
        "count": count,
        "results": [
            {
                "id": f"job-{idx}",
                "title": f"{role_title} {idx}",
                "company": {"display_name": f"TechCorp {idx}"},
                "location": {"display_name": city},
                "salary_min": 100000 + idx * 5000,
                "salary_max": 140000 + idx * 5000,
                "salary_is_predicted": "0",
                "created": "2026-04-01T00:00:00Z",
                "description": f"Looking for a {role_title} skilled in Python, SQL, and Tableau.",
                "redirect_url": f"https://example.com/jobs/{idx}",
            }
            for idx in range(1, count + 1)
        ],
    }


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(jobs_api, "CACHE_DIR", tmp_path / "adzuna_cache")
    monkeypatch.setenv("ADZUNA_CACHE", "false")
    monkeypatch.setattr(jobs_api.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        jobs_api,
        "load_adzuna_settings",
        lambda: AdzunaSettings(
            adzuna_app_id="test-id",
            adzuna_app_key="test-key",
            adzuna_default_country="in",
        ),
    )


def test_save_sample_clear_request_writes_all_files(monkeypatch, tmp_path):
    """--save-sample on a clear request writes all expected files with questions.json == []."""
    fake_llm = _FakeSampleLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload(role_title="Data Analyst", city="Bangalore")
        ),
    )

    sample_dir = tmp_path / "samples" / "clear_request"
    rc = app_main.main(["Data Analyst, Bangalore", "--save-sample", str(sample_dir)])
    assert rc == 0

    assert EXPECTED_SAMPLE_FILES.issubset({p.name for p in sample_dir.iterdir()})
    assert (sample_dir / "input.txt").read_text(encoding="utf-8").strip() == "Data Analyst, Bangalore"
    assert json.loads((sample_dir / "questions.json").read_text(encoding="utf-8")) == []
    assert json.loads((sample_dir / "answers.json").read_text(encoding="utf-8")) == []

    postings = json.loads((sample_dir / "postings.json").read_text(encoding="utf-8"))
    assert len(postings) >= 1
    assert "raw" in postings[0]

    trace = json.loads((sample_dir / "graph_trace.json").read_text(encoding="utf-8"))
    assert trace["interrupt_fired"] is False
    assert trace["pause_thread_id"] is None
    assert trace["resume_thread_id"] is None
    assert "clarify" not in trace["node_order"]
    assert trace["relevant_count"] >= 1
    assert trace["fetched_count"] >= trace["relevant_count"]

    transcript = (sample_dir / "transcript.txt").read_text(encoding="utf-8")
    assert "Thread ID:" in transcript
    assert "Output artifacts:" in transcript
    assert (sample_dir / "brief.md").read_text(encoding="utf-8").strip()
    assert json.loads((sample_dir / "brief.json").read_text(encoding="utf-8"))["summary"]
    assert "# Run Notes" in (sample_dir / "run_notes.md").read_text(encoding="utf-8")


def test_save_sample_ambiguous_request_records_interrupt_and_matching_thread_ids(
    monkeypatch, tmp_path
):
    """--save-sample on an ambiguous request records questions, answers, and matching pause/resume thread_ids."""
    fake_llm = _FakeSampleLLM(ambiguous=True)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload(role_title="Software Engineer", city="Austin")
        ),
    )

    answers_iter = iter(["Software", "Austin"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers_iter))

    sample_dir = tmp_path / "samples" / "ambiguous_request"
    rc = app_main.main(["Engineer, Texas", "--save-sample", str(sample_dir)])
    assert rc == 0

    assert EXPECTED_SAMPLE_FILES.issubset({p.name for p in sample_dir.iterdir()})
    assert (sample_dir / "input.txt").read_text(encoding="utf-8").strip() == "Engineer, Texas"

    questions = json.loads((sample_dir / "questions.json").read_text(encoding="utf-8"))
    assert len(questions) == 2

    answers = json.loads((sample_dir / "answers.json").read_text(encoding="utf-8"))
    assert answers == ["Software", "Austin"]

    trace = json.loads((sample_dir / "graph_trace.json").read_text(encoding="utf-8"))
    assert trace["interrupt_fired"] is True
    assert trace["thread_id"]
    assert trace["pause_thread_id"] == trace["thread_id"]
    assert trace["resume_thread_id"] == trace["thread_id"]
    assert "clarify" in trace["node_order"]

    transcript = (sample_dir / "transcript.txt").read_text(encoding="utf-8")
    assert "Clarification needed:" in transcript
    assert "Software" in transcript
    assert "Austin" in transcript
    assert "Output artifacts:" in transcript


def test_clear_then_ambiguous_different_dirs_produce_distinct_traces(monkeypatch, tmp_path):
    """Sequential clear and ambiguous runs into different dirs record independent traces and counts."""
    clear_llm = _FakeSampleLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: clear_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: clear_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload(role_title="Data Analyst", city="Bangalore", count=5)
        ),
    )

    clear_dir = tmp_path / "samples" / "clear_request"
    assert app_main.main(["Data Analyst, Bangalore", "--save-sample", str(clear_dir)]) == 0
    clear_trace = json.loads((clear_dir / "graph_trace.json").read_text(encoding="utf-8"))

    ambig_llm = _FakeSampleLLM(ambiguous=True)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: ambig_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: ambig_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload(role_title="Software Engineer", city="Austin", count=2)
        ),
    )
    answers_iter = iter(["Software", "Austin"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers_iter))

    ambig_dir = tmp_path / "samples" / "ambiguous_request"
    assert app_main.main(["Engineer, Texas", "--save-sample", str(ambig_dir)]) == 0
    ambig_trace = json.loads((ambig_dir / "graph_trace.json").read_text(encoding="utf-8"))

    assert clear_trace["interrupt_fired"] is False
    assert "clarify" not in clear_trace["node_order"]

    assert ambig_trace["interrupt_fired"] is True
    assert "clarify" in ambig_trace["node_order"]
    assert ambig_trace["pause_thread_id"] == ambig_trace["thread_id"]
    assert ambig_trace["resume_thread_id"] == ambig_trace["thread_id"]
    assert ambig_trace["thread_id"] != clear_trace["thread_id"]
    assert ambig_trace["fetched_count"] != clear_trace["fetched_count"]
    assert ambig_trace["relevant_count"] == 2
    assert clear_trace["relevant_count"] == 5


def test_rerun_same_sample_dir_clears_stale_files(monkeypatch, tmp_path):
    """Re-running --save-sample into the same dir deletes stale files and old trace data."""
    sample_dir = tmp_path / "samples" / "reused"
    sample_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / "stale_file.txt").write_text("old artifact", encoding="utf-8")
    stale_subdir = sample_dir / "stale_subdir"
    stale_subdir.mkdir()
    (stale_subdir / "nested.txt").write_text("nested stale", encoding="utf-8")
    (sample_dir / "graph_trace.json").write_text(
        json.dumps({"thread_id": "stale-thread-id", "fetched_count": 999}),
        encoding="utf-8",
    )

    fake_llm = _FakeSampleLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeHttpResponse(
            200, _make_adzuna_payload(role_title="Data Analyst", city="Bangalore", count=2)
        ),
    )

    rc = app_main.main(["Data Analyst, Bangalore", "--save-sample", str(sample_dir)])
    assert rc == 0

    current_names = {p.name for p in sample_dir.iterdir()}
    assert "stale_file.txt" not in current_names
    assert "stale_subdir" not in current_names
    assert current_names == EXPECTED_SAMPLE_FILES

    trace = json.loads((sample_dir / "graph_trace.json").read_text(encoding="utf-8"))
    assert trace["thread_id"] != "stale-thread-id"
    assert trace["relevant_count"] == 2
