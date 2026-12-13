"""Offline unit and integration tests for the optional second HITL pause (approve_plan)."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import app.graph.nodes as graph_nodes
import app.main as app_main
import app.services.skill_analysis as skill_analysis
import app.tools.jobs_api as jobs_api
from app.graph.workflow import build_graph
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import BriefNarrative
from app.schemas.search_plan import SearchPlan
from app.services.skill_analysis import SkillExtractionBatch


class _FakePlanFlowLLM:
    """Fake LLM supporting full graph runs with configurable intake/clarity/plan."""

    def __init__(self, *, ambiguous: bool = False):
        self._ambiguous = ambiguous
        self._clarity_calls = 0

    def with_structured_output(self, schema):
        if schema is IntakeParse:
            fn = lambda _m: (
                IntakeParse(role="Engineer", location="Texas")
                if self._ambiguous
                else IntakeParse(role="Data Analyst", location="Bangalore")
            )
        elif schema is ClarityAssessment:
            def _clarity(_m):
                self._clarity_calls += 1
                if not self._ambiguous:
                    return ClarityAssessment(
                        is_clear=True, role="Data Analyst", location="Bangalore", questions=[]
                    )
                if self._clarity_calls == 1:
                    return ClarityAssessment(
                        is_clear=False,
                        role="Engineer",
                        location="Texas",
                        questions=["Which engineering discipline?", "Which city in Texas?"],
                    )
                return ClarityAssessment(
                    is_clear=True, role="Software Engineer", location="Austin", questions=[]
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
                max_days_old=30,
                target_postings=100,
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


def _install_search_tool_recorder(monkeypatch, role_prefix: str = "Data Analyst"):
    """Replace graph_nodes.search_jobs with a fake recording every tool call args."""
    recorded_calls: list[dict[str, Any]] = []

    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args: dict[str, Any]):
            recorded_calls.append(dict(args))
            what = str(args.get("what") or role_prefix)
            where = str(args.get("where") or "Bangalore")
            postings = [
                {
                    "id": f"rec-{what}-{args.get('page', 1)}-{i}",
                    "title": f"{what} {i}",
                    "company": f"Co {i}",
                    "location": where,
                    "salary_min": 500000 + i * 1000,
                    "salary_max": 700000 + i * 1000,
                    "salary_is_predicted": "0",
                    "created": "2026-12-10T00:00:00Z",
                    "description": f"{what} role using SQL and Python.",
                    "redirect_url": f"https://example.com/{i}",
                    "raw": {"id": f"rec-{what}-{i}", "title": f"{what} {i}"},
                }
                for i in range(1, 35)
            ]
            return {
                "ok": True,
                "status_code": 200,
                "country": args.get("country", "in"),
                "page": args.get("page", 1),
                "what": what,
                "where": where,
                "cached": False,
                "fetched_at": "2026-12-12T00:00:00+00:00",
                "total_count": 34,
                "returned_count": len(postings),
                "skipped_malformed": 0,
                "postings": postings,
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())
    return recorded_calls


@pytest.fixture(autouse=True)
def _isolate_plan_env(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(jobs_api, "CACHE_DIR", tmp_path / "adzuna_cache")
    monkeypatch.setenv("ADZUNA_CACHE", "false")


def test_default_run_never_pauses_for_plan_approval(monkeypatch):
    """Default runs (approve_plan omitted/False) go straight from plan_search to fetch_postings."""
    fake_llm = _FakePlanFlowLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    calls = _install_search_tool_recorder(monkeypatch)

    app = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "plan-default-off"}},
    )
    assert "__interrupt__" not in result
    assert calls
    assert not any("approve_plan:" in n for n in result["run_notes"])


def test_approve_plan_pauses_and_approve_fetches_original_plan(monkeypatch):
    """With approve_plan=True, graph pauses after plan_search and approve uses the original plan."""
    fake_llm = _FakePlanFlowLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    calls = _install_search_tool_recorder(monkeypatch)

    app = build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "plan-approve-1"}}
    paused = app.invoke({"request_raw": "Data Analyst, Bangalore", "approve_plan": True}, config=cfg)

    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["kind"] == "plan_approval"
    assert payload["plan"]["location"] == "Bangalore"
    assert payload["plan"]["title_variants"] == [
        "Data Analyst",
        "Junior Data Analyst",
        "Senior Data Analyst",
    ]
    assert calls == []

    resumed = app.invoke(Command(resume={"action": "approve"}), config=cfg)
    assert "__interrupt__" not in resumed
    assert "approve_plan: plan approved by user" in resumed["run_notes"]
    assert {c["what"] for c in calls} >= {"Data Analyst", "Junior Data Analyst", "Senior Data Analyst"}
    assert all(c["where"] == "Bangalore" and c["max_days_old"] == 30 for c in calls)


def test_approve_plan_edit_updates_search_tool_arguments(monkeypatch):
    """Edited plan fields flow directly to search_jobs calls and appear in run_notes."""
    fake_llm = _FakePlanFlowLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    calls = _install_search_tool_recorder(monkeypatch)

    app = build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "plan-edit-1"}}
    paused = app.invoke({"request_raw": "Data Analyst, Bangalore", "approve_plan": True}, config=cfg)
    assert paused["__interrupt__"][0].value["kind"] == "plan_approval"

    edit_decision = {
        "action": "edit",
        "title_variants": ["Data Analyst", "SQL Analyst"],
        "location": "Pune",
        "max_days_old": 14,
        "target_postings": 40,
    }
    resumed = app.invoke(Command(resume=edit_decision), config=cfg)

    assert "__interrupt__" not in resumed
    assert resumed["search_plan"]["location"] == "Pune"
    assert resumed["search_plan"]["max_days_old"] == 14
    assert resumed["search_plan"]["target_postings"] == 40
    assert resumed["search_plan"]["title_variants"] == ["Data Analyst", "SQL Analyst"]
    assert any("plan edited by user:" in n for n in resumed["run_notes"])
    assert calls
    assert all(c["where"] == "Pune" and c["max_days_old"] == 14 for c in calls)
    assert {c["what"] for c in calls} == {"Data Analyst", "SQL Analyst"}


def test_approve_plan_sanitizes_oversized_and_rejects_malformed_edits(monkeypatch):
    """Oversized edits are clamped; malformed edits are rejected cleanly keeping original plan."""
    fake_llm = _FakePlanFlowLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    calls = _install_search_tool_recorder(monkeypatch)

    app = build_graph(checkpointer=MemorySaver())

    # 1. Oversized values clamped to 6 unique variants, days 1..90, target 10..200.
    cfg_over = {"configurable": {"thread_id": "plan-oversized-1"}}
    app.invoke({"request_raw": "Data Analyst, Bangalore", "approve_plan": True}, config=cfg_over)
    resumed_over = app.invoke(
        Command(
            resume={
                "action": "edit",
                "title_variants": [
                    "  Data Analyst  ",
                    "data analyst",  # duplicate after trimming
                    "Senior Data Analyst",
                    "Junior Data Analyst",
                    "Business Data Analyst",
                    "Product Data Analyst",
                    "Marketing Data Analyst",
                    "Operations Data Analyst",
                ],
                "max_days_old": 500,
                "target_postings": 999,
            }
        ),
        config=cfg_over,
    )
    assert len(resumed_over["search_plan"]["title_variants"]) == 6
    assert resumed_over["search_plan"]["max_days_old"] == 90
    assert resumed_over["search_plan"]["target_postings"] == 200

    # 2. Malformed payload (non-numeric max_days_old) rejects cleanly and keeps original plan.
    calls.clear()
    cfg_bad = {"configurable": {"thread_id": "plan-malformed-1"}}
    app.invoke({"request_raw": "Data Analyst, Bangalore", "approve_plan": True}, config=cfg_bad)
    resumed_bad = app.invoke(
        Command(resume={"action": "edit", "max_days_old": "not-an-int", "location": "Mumbai"}),
        config=cfg_bad,
    )
    assert "__interrupt__" not in resumed_bad
    assert any("rejected invalid max_days_old" in n.lower() for n in resumed_bad["run_notes"])
    assert all(c["where"] == "Bangalore" and c["max_days_old"] == 30 for c in calls)


def test_approve_plan_drops_off_role_edited_variants_with_note(monkeypatch):
    """Off-role variants added during edit are dropped by filter_title_variants with a run_notes entry."""
    fake_llm = _FakePlanFlowLLM(ambiguous=False)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    calls = _install_search_tool_recorder(monkeypatch)

    app = build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "plan-off-role-1"}}
    app.invoke({"request_raw": "Data Analyst, Bangalore", "approve_plan": True}, config=cfg)

    resumed = app.invoke(
        Command(
            resume={
                "action": "edit",
                "title_variants": ["Data Analyst", "Mechanical Engineer", "Data Engineer", "Senior Data Analyst"],
            }
        ),
        config=cfg,
    )
    assert resumed["search_plan"]["title_variants"] == ["Data Analyst", "Senior Data Analyst"]
    assert any(
        "dropped off-role variant" in n and "Mechanical Engineer" in n
        for n in resumed["run_notes"]
    )
    assert {c["what"] for c in calls} == {"Data Analyst", "Senior Data Analyst"}


def test_approve_plan_is_side_effect_free_before_interrupt(monkeypatch):
    """Re-execution of approve_plan on resume invokes zero LLM calls and zero filter calls pre-interrupt."""
    fake_llm = _FakePlanFlowLLM(ambiguous=False)
    llm_calls = {"n": 0}
    filter_calls = {"n": 0}

    orig_with_structured = fake_llm.with_structured_output

    def _counting_with_structured(schema):
        runner = orig_with_structured(schema)

        class _CountingRunner:
            def invoke(self, msgs):
                llm_calls["n"] += 1
                return runner.invoke(msgs)

        return _CountingRunner()

    fake_llm.with_structured_output = _counting_with_structured
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    _install_search_tool_recorder(monkeypatch)

    orig_filter = graph_nodes.filter_title_variants

    def _counting_filter(variants, role):
        filter_calls["n"] += 1
        return orig_filter(variants, role)

    monkeypatch.setattr(graph_nodes, "filter_title_variants", _counting_filter)

    app = build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "plan-side-effect-free"}}
    paused = app.invoke({"request_raw": "Data Analyst, Bangalore", "approve_plan": True}, config=cfg)
    assert "__interrupt__" in paused
    llm_calls_before_resume = llm_calls["n"]
    filter_calls_before_resume = filter_calls["n"]

    resumed = app.invoke(
        Command(resume={"action": "edit", "title_variants": ["Data Analyst", "BI Analyst"]}),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    # filter_title_variants ran exactly once inside approve_plan (after interrupt() returned), never before.
    assert filter_calls["n"] == filter_calls_before_resume + 1
    assert sum(1 for n in resumed["run_notes"] if n.startswith("approve_plan:")) == 1
    assert llm_calls_before_resume >= 3


def test_clarification_and_plan_approval_both_fire_on_one_thread(monkeypatch):
    """Ambiguous request with approve_plan=True pauses at clarify AND approve_plan on the same thread_id."""
    fake_llm = _FakePlanFlowLLM(ambiguous=True)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    calls = _install_search_tool_recorder(monkeypatch, role_prefix="Software Engineer")

    app = build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "dual-pause-thread"}}

    pause_1 = app.invoke({"request_raw": "Engineer, Texas", "approve_plan": True}, config=cfg)
    assert pause_1["__interrupt__"][0].value["kind"] == "clarification"
    assert calls == []

    pause_2 = app.invoke(Command(resume=["Software Engineer", "Austin"]), config=cfg)
    assert pause_2["__interrupt__"][0].value["kind"] == "plan_approval"
    assert pause_2["__interrupt__"][0].value["plan"]["location"] == "Austin, Texas"
    assert calls == []

    final = app.invoke(
        Command(
            resume={
                "action": "edit",
                "title_variants": ["Software Engineer", "Backend Engineer"],
                "max_days_old": 7,
            }
        ),
        config=cfg,
    )
    assert "__interrupt__" not in final
    assert any("plan edited by user:" in n for n in final["run_notes"])
    assert calls
    assert all(c["max_days_old"] == 7 and c["where"] == "Austin, Texas" for c in calls)


def test_cli_approve_plan_with_save_sample_records_both_pauses(monkeypatch, tmp_path):
    """CLI --approve-plan + --save-sample handles both pauses on one thread and records trace fields."""
    fake_llm = _FakePlanFlowLLM(ambiguous=True)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: fake_llm)
    calls = _install_search_tool_recorder(monkeypatch, role_prefix="Software Engineer")

    sample_dir = tmp_path / "dual_pause_sample"
    # Sequence: 2 clarification answers, "e" to edit plan, variants, blank loc, "7" days, blank target.
    answers_iter = iter(
        [
            "Software Engineer",
            "Austin",
            "e",
            "Software Engineer, Full Stack Developer",
            "",
            "7",
            "",
        ]
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers_iter))

    exit_code = app_main.main(
        ["Engineer, Texas", "--approve-plan", "--save-sample", str(sample_dir)]
    )
    assert exit_code == 0

    trace = json.loads((sample_dir / "graph_trace.json").read_text(encoding="utf-8"))
    assert trace["interrupt_fired"] is True
    assert trace["interrupt_count"] == 2
    assert trace["pause_kinds"] == ["clarification", "plan_approval"]
    assert len(trace["pause_thread_ids"]) == 2
    assert len(trace["resume_thread_ids"]) == 2
    assert set(trace["pause_thread_ids"] + trace["resume_thread_ids"]) == {trace["thread_id"]}
    assert "clarify" in trace["node_order"]
    assert "approve_plan" in trace["node_order"]

    transcript = (sample_dir / "transcript.txt").read_text(encoding="utf-8")
    assert "Press Enter to approve, or type e to edit:" in transcript
    assert all(c["max_days_old"] == 7 for c in calls)
    assert {c["what"] for c in calls} == {"Software Engineer", "Full Stack Developer"}
