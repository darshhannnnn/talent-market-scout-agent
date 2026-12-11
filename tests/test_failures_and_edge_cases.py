"""End-to-end failure path, fallback, scale, and CLI entry-point tests (offline mocks)."""

from __future__ import annotations

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import app.graph.nodes as graph_nodes
import app.main as app_main
import app.services.skill_analysis as skill_analysis
import app.tools.jobs_api as jobs_api
from app.config import AdzunaSettings
from app.graph.workflow import build_graph
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import BriefNarrative, MarketBrief
from app.schemas.search_plan import SearchPlan
from app.services.skill_analysis import PostingSkills, SkillExtractionBatch


class _FakeResponse:
    def __init__(self, status_code: int, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        if self._payload is None:
            raise ValueError("invalid json")
        return self._payload


class _ScriptedLLM:
    def __init__(
        self,
        *,
        fail_schemas: set[type] | None = None,
        fail_bind_tools: bool = False,
        intake_fn=None,
        clarity_fn=None,
        plan_fn=None,
        skills_fn=None,
        brief_fn=None,
    ):
        self._fail_schemas = fail_schemas or set()
        self._fail_bind_tools = fail_bind_tools
        self._intake_fn = intake_fn
        self._clarity_fn = clarity_fn
        self._plan_fn = plan_fn
        self._skills_fn = skills_fn
        self._brief_fn = brief_fn

    def with_structured_output(self, schema):
        if schema in self._fail_schemas:
            class _Boom:
                def invoke(self, _msgs):
                    raise RuntimeError(f"forced LLM failure for {schema.__name__}")

            return _Boom()

        fn_map = {
            IntakeParse: self._intake_fn
            or (lambda _m: IntakeParse(role="Data Analyst", location="Bangalore")),
            ClarityAssessment: self._clarity_fn
            or (lambda _m: ClarityAssessment(is_clear=True, role="Data Analyst", location="Bangalore", questions=[])),
            SearchPlan: self._plan_fn
            or (
                lambda _m: SearchPlan(
                    country="in",
                    title_variants=["Data Analyst", "BI Analyst", "SQL Analyst"],
                    location="Bangalore",
                )
            ),
            SkillExtractionBatch: self._skills_fn
            or (lambda _m: SkillExtractionBatch(items=[])),
            BriefNarrative: self._brief_fn
            or (
                lambda _m: BriefNarrative(
                    summary="First advertised summary sentence. Second advertised sentence.",
                    insight_texts=["A", "B", "C", "D", "E"],
                    suggested_job_title="Data Analyst",
                )
            ),
        }
        fn = fn_map[schema]

        class _Runner:
            def invoke(self, msgs):
                return fn(msgs)

        return _Runner()

    def bind_tools(self, _tools):
        if self._fail_bind_tools:
            class _ToolBoom:
                def invoke(self, _msgs):
                    raise RuntimeError("forced LLM tool-binding failure")

            return _ToolBoom()

        class _NoTools:
            def invoke(self, _msgs):
                return AIMessage(content="", tool_calls=[])

        return _NoTools()


@pytest.fixture(autouse=True)
def _isolate_env_and_fs(monkeypatch, tmp_path):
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


@pytest.mark.parametrize(
    ("http_effect", "expected_reason"),
    [
        (lambda *_a, **_kw: _FakeResponse(401, text="Unauthorized"), "401"),
        (lambda *_a, **_kw: _FakeResponse(403, text="Forbidden"), "403"),
        (lambda *_a, **_kw: _FakeResponse(429, text="Rate limit"), "429"),
        (lambda *_a, **_kw: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")), "timed out"),
        (lambda *_a, **_kw: _FakeResponse(503, text="Service Unavailable"), "503"),
        (lambda *_a, **_kw: _FakeResponse(200, payload=None, text="<html>bad</html>"), "invalid json"),
        (lambda *_a, **_kw: _FakeResponse(200, payload={"count": 2, "results": ["bad", {"id": "x"}]}), "0"),
    ],
)
def test_adzuna_failures_complete_gracefully_with_no_data_retrieved_brief(
    monkeypatch, http_effect, expected_reason
):
    """All Adzuna error modes complete with a valid brief stating 'no data retrieved'."""
    fake_llm = _ScriptedLLM(fail_schemas={BriefNarrative})
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(jobs_api.httpx, "get", http_effect)

    app = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": f"err-{expected_reason}"}},
    )

    brief = MarketBrief.model_validate(result["final_report"])
    assert brief.run_notes.postings_analysed == 0
    assert brief.run_notes.data_limited is True
    assert "no data retrieved" in brief.summary.lower()
    if expected_reason != "0":
        assert expected_reason in brief.summary.lower()
        assert any(expected_reason in f.lower() for f in brief.run_notes.failures)


@pytest.mark.parametrize(
    "failing_target",
    [
        "intake",
        "assess_clarity",
        "plan_search",
        "fetch_postings",
        "skill_analysis",
        "write_brief",
    ],
)
def test_individual_llm_node_failures_all_fall_back_gracefully(monkeypatch, failing_target):
    """Forcing an LLM failure in each LLM node falls back deterministically and records run_notes."""
    fail_map = {
        "intake": {IntakeParse},
        "assess_clarity": {ClarityAssessment},
        "plan_search": {SearchPlan},
        "skill_analysis": {SkillExtractionBatch},
        "write_brief": {BriefNarrative},
    }
    fake_llm = _ScriptedLLM(
        fail_schemas=fail_map.get(failing_target, set()),
        fail_bind_tools=(failing_target == "fetch_postings"),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)

    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeResponse(
            200,
            {
                "count": 2,
                "results": [
                    {
                        "id": "ok-1",
                        "title": "Data Analyst",
                        "company": {"display_name": "Alpha"},
                        "location": {"display_name": "Bangalore"},
                        "description": "Requires Python and SQL.",
                    }
                ],
            },
        ),
    )

    app = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": f"llm-fail-{failing_target}"}},
    )

    brief = MarketBrief.model_validate(result["final_report"])
    assert result["final_report"]["rendered"] is True
    assert any("fallback" in n.lower() or "failed" in n.lower() for n in result["run_notes"])
    assert len(brief.run_notes.failures) >= 1


def test_end_to_end_450_postings_3_batches_mixed_salaries_and_currency(monkeypatch):
    """450 postings run end-to-end through 3 skill batches with mixed salaries & currency conversion."""
    batch_sizes: list[int] = []

    def _batch_skills(msgs):
        import json

        rows = json.loads(msgs[-1].content)
        batch_sizes.append(len(rows))
        return SkillExtractionBatch(
            items=[PostingSkills(posting_id=r["posting_id"], skills=["Python", "SQL"]) for r in rows]
        )

    fake_llm = _ScriptedLLM(
        intake_fn=lambda _m: IntakeParse(role="Data Analyst", location="Bangalore", currency="USD"),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True, role="Data Analyst", location="Bangalore", currency="USD", questions=[]
        ),
        skills_fn=_batch_skills,
        fail_schemas={BriefNarrative},
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)

    # Mock search_jobs returning 150 distinct postings per variant (3 variants * 150 = 450 postings).
    counter = {"n": 0}

    class _LargeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            counter["n"] += 1
            batch = []
            for i in range(150):
                idx = (counter["n"] - 1) * 150 + i
                # Mix annual, hourly (500), monthly (50000), predicted, implausible, missing
                if idx % 6 == 0:
                    s_min, s_max, pred = 800_000, 1_200_000, "0"
                elif idx % 6 == 1:
                    s_min, s_max, pred = 500, 500, "0"  # hourly INR
                elif idx % 6 == 2:
                    s_min, s_max, pred = 50_000, 50_000, "0"  # monthly INR
                elif idx % 6 == 3:
                    s_min, s_max, pred = 900_000, 900_000, "1"  # predicted -> excluded
                elif idx % 6 == 4:
                    s_min, s_max, pred = 5, 5, "0"  # implausible -> excluded
                else:
                    s_min, s_max, pred = None, None, "0"  # missing
                batch.append(
                    {
                        "id": f"bulk-{idx}",
                        "title": args["what"],
                        "company": f"Corp-{idx}",
                        "location": "Bangalore",
                        "salary_min": s_min,
                        "salary_max": s_max,
                        "salary_is_predicted": pred,
                        "created": "2026-12-05T00:00:00Z",
                        "description": "Python and SQL required.",
                        "redirect_url": f"https://adzuna.example/{idx}",
                        "raw": {"id": f"bulk-{idx}"},
                    }
                )
            return {
                "ok": True,
                "total_count": 450,
                "returned_count": len(batch),
                "skipped_malformed": 0,
                "postings": batch,
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _LargeSearchTool())

    app = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {"request_raw": "Data Analyst, Bangalore in USD"},
        config={"configurable": {"thread_id": "bulk-450"}},
    )

    assert result["relevant_count"] == 450
    assert batch_sizes == [200, 200, 50]
    assert result["analysis"]["batches"] == 3
    comp = result["analysis"]["compensation"]
    assert comp["currency"] == "USD"
    assert comp["converted_hourly_count"] == 75
    assert comp["converted_monthly_count"] == 75
    assert comp["excluded_predicted_count"] == 75
    assert comp["excluded_implausible_count"] == 75
    brief = MarketBrief.model_validate(result["final_report"])
    assert brief.recommendations.salary_band.currency == "USD"
    assert any("CURRENCY_RATE_AS_OF" in a for a in brief.run_notes.assumptions)


def test_few_postings_3_sets_data_limited_caps_confidence_and_valid_outlook(monkeypatch):
    """3 postings produce a valid brief with data_limited=True and confidence capped <= Medium."""
    fake_llm = _ScriptedLLM(fail_schemas={BriefNarrative})
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)

    class _SmallTool:
        name = "search_jobs"

        def invoke(self, args):
            if args["what"] != "Data Analyst":
                return {"ok": True, "total_count": 0, "returned_count": 0, "skipped_malformed": 0, "postings": []}
            return {
                "ok": True,
                "total_count": 3,
                "returned_count": 3,
                "skipped_malformed": 0,
                "postings": [
                    {
                        "id": f"few-{i}",
                        "title": "Data Analyst",
                        "company": f"SmallCo-{i}",
                        "location": "Bangalore",
                        "created": "2026-12-01T00:00:00Z",
                    }
                    for i in range(3)
                ],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _SmallTool())

    app = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "few-3"}},
    )

    brief = MarketBrief.model_validate(result["final_report"])
    assert brief.run_notes.data_limited is True
    assert brief.run_notes.postings_analysed == 3
    assert all(ins.confidence != "High" for ins in brief.insights)
    assert brief.hiring_outlook.rating == "Hard to fill"


def test_main_entry_point_cli_one_shot_and_fatal_error(monkeypatch, capsys):
    """python -m app.main handles one-shot argument and exits non-zero cleanly on fatal error."""
    fake_llm = _ScriptedLLM(fail_schemas={BriefNarrative})
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(
        jobs_api.httpx,
        "get",
        lambda *_a, **_kw: _FakeResponse(
            200,
            {
                "count": 1,
                "results": [
                    {
                        "id": "cli-1",
                        "title": "Data Analyst",
                        "company": {"display_name": "CliCo"},
                        "location": {"display_name": "Bangalore"},
                        "description": "Python and SQL.",
                    }
                ],
            },
        ),
    )

    exit_ok = app_main.main(["Data Analyst, Bangalore"])
    captured = capsys.readouterr()
    assert exit_ok == 0
    assert "Output artifacts:" in captured.out

    # Fatal failure exits non-zero with readable message, no stack trace
    monkeypatch.setattr(
        app_main,
        "build_graph",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom-fatal")),
    )
    exit_err = app_main.main(["Data Analyst, Bangalore"])
    captured_err = capsys.readouterr()
    assert exit_err == 1
    assert "Fatal error (RuntimeError): boom-fatal" in captured_err.err
    assert "Traceback" not in captured_err.err
