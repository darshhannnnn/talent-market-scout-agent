"""Offline unit and integration tests for LangGraph Send API parallel skill extraction."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, Send

import app.graph.nodes as graph_nodes
import app.services.skill_analysis as skill_analysis
import app.tools.jobs_api as jobs_api
from app.config import get_max_parallel_batches
from app.graph.edges import route_after_clean
from app.graph.workflow import build_graph
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import BriefNarrative, MarketBrief
from app.schemas.search_plan import SearchPlan
from app.services.skill_analysis import (
    PostingSkills,
    SkillExtractionBatch,
    analyze_skills,
    merge_batch_skill_results,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def _make_posting(pid: str, title: str = "Data Analyst", desc: str = "SQL and Python required.") -> dict[str, Any]:
    return {
        "id": pid,
        "title": title,
        "company": f"Co-{pid}",
        "location": "Bangalore",
        "salary_min": 600000,
        "salary_max": 900000,
        "salary_is_predicted": "0",
        "created": "2026-12-10T00:00:00Z",
        "description": desc,
        "redirect_url": f"https://example.com/{pid}",
        "raw": {"id": pid, "title": title, "description": desc},
    }


class _DeterministicMapReduceLLM:
    """Thread-safe fake LLM for testing Send fan-out, retries, concurrency, and HITL."""

    def __init__(
        self,
        *,
        ambiguous: bool = False,
        fail_if_pid: str | None = None,
        delay_seconds: float = 0.0,
    ):
        self._ambiguous = ambiguous
        self._fail_if_pid = fail_if_pid
        self._delay_seconds = delay_seconds
        self._lock = threading.Lock()
        self._clarity_calls = 0
        self.active_skill_calls = 0
        self.peak_skill_calls = 0

    def with_structured_output(self, schema):
        parent = self

        if schema is IntakeParse:
            fn = lambda _m: (
                IntakeParse(role="Engineer", location="Texas")
                if parent._ambiguous
                else IntakeParse(role="Data Analyst", location="Bangalore")
            )
        elif schema is ClarityAssessment:
            def _clarity(_m):
                with parent._lock:
                    parent._clarity_calls += 1
                    call_n = parent._clarity_calls
                if not parent._ambiguous:
                    return ClarityAssessment(
                        is_clear=True, role="Data Analyst", location="Bangalore", questions=[]
                    )
                if call_n == 1:
                    return ClarityAssessment(
                        is_clear=False,
                        role="Engineer",
                        location="Texas",
                        questions=["Which discipline?", "Which city?"],
                    )
                return ClarityAssessment(
                    is_clear=True, role="Software Engineer", location="Austin", questions=[]
                )

            fn = _clarity
        elif schema is SearchPlan:
            fn = lambda _m: SearchPlan(
                country="us" if parent._ambiguous else "in",
                title_variants=(
                    ["Software Engineer"] if parent._ambiguous else ["Data Analyst"]
                ),
                location="Austin, Texas" if parent._ambiguous else "Bangalore",
            )
        elif schema is SkillExtractionBatch:
            def _skills(messages):
                rows = json.loads(messages[-1].content)
                with parent._lock:
                    parent.active_skill_calls += 1
                    if parent.active_skill_calls > parent.peak_skill_calls:
                        parent.peak_skill_calls = parent.active_skill_calls
                try:
                    if parent._delay_seconds > 0:
                        time.sleep(parent._delay_seconds)
                    if parent._fail_if_pid and any(r["posting_id"] == parent._fail_if_pid for r in rows):
                        raise RuntimeError(f"Simulated LLM failure for batch containing {parent._fail_if_pid}")
                    items = []
                    for r in rows:
                        # Deterministic per-posting extra skill beyond keywords to verify real merge.
                        idx_num = sum(ord(ch) for ch in str(r["posting_id"]))
                        extra = ["dbt", "Looker"] if idx_num % 2 == 0 else ["Snowflake"]
                        items.append(PostingSkills(posting_id=r["posting_id"], skills=extra))
                    return SkillExtractionBatch(items=items)
                finally:
                    with parent._lock:
                        parent.active_skill_calls -= 1

            fn = _skills
        elif schema is BriefNarrative:
            fn = lambda _m: BriefNarrative(
                summary=(
                    "Advertised postings show steady employer demand. "
                    "Pay transparency remains limited."
                ),
                insight_texts=["A", "B", "C", "D", "E"],
                suggested_job_title="Software Engineer" if parent._ambiguous else "Data Analyst",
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


def _install_search_postings(monkeypatch, postings: list[dict[str, Any]]):
    class _FixedSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            return {
                "ok": True,
                "status_code": 200,
                "country": args.get("country", "in"),
                "page": args.get("page", 1),
                "what": args.get("what", "Data Analyst"),
                "where": args.get("where", "Bangalore"),
                "cached": False,
                "fetched_at": "2026-12-12T00:00:00+00:00",
                "total_count": len(postings),
                "returned_count": len(postings),
                "skipped_malformed": 0,
                "postings": postings,
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FixedSearchTool())


@pytest.fixture(autouse=True)
def _isolate_send_env(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(jobs_api, "CACHE_DIR", tmp_path / "adzuna_cache")
    monkeypatch.setenv("ADZUNA_CACHE", "false")


def test_send_router_450_postings_and_identical_full_graph_results(monkeypatch):
    """4a: Router returns 3 Sends (200, 200, 50); full graph output matches sequential analyze_skills."""
    postings_450 = [
        _make_posting(
            f"p-{i}",
            title="Data Analyst",
            desc="Requires SQL, Python, and Tableau." if i % 3 == 0 else "Requires Excel and SQL.",
        )
        for i in range(450)
    ]

    sends = route_after_clean({"relevant_count": 450, "retry_count": 0, "postings": postings_450})
    assert isinstance(sends, list)
    assert len(sends) == 3
    assert all(isinstance(s, Send) for s in sends)
    assert [s.node for s in sends] == ["extract_batch", "extract_batch", "extract_batch"]
    assert [s.arg["batch_index"] for s in sends] == [0, 1, 2]
    assert [len(s.arg["batch_postings"]) for s in sends] == [200, 200, 50]

    seq_llm = _DeterministicMapReduceLLM()
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: seq_llm)
    sequential = analyze_skills(postings_450)

    graph_llm = _DeterministicMapReduceLLM()
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: graph_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: graph_llm)
    _install_search_postings(monkeypatch, postings_450)

    app = build_graph(checkpointer=MemorySaver())
    res = app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "send-450"}, "max_concurrency": get_max_parallel_batches()},
    )

    assert res["analysis"]["batches"] == 3
    assert res["analysis"]["skills"]["by_skill"] == sequential["by_skill"]
    assert res["analysis"]["skills"]["skills"] == sequential["skills"]
    assert res["batch_skill_results"] == []
    assert any("3 parallel batches (Send API)" in n for n in res["run_notes"])
    for skill_name, stats in res["analysis"]["skills"]["by_skill"].items():
        assert len(stats["posting_ids"]) == len(set(stats["posting_ids"])) == stats["count"], skill_name


def test_merge_batch_skill_results_order_independent():
    """4b: Shuffling arrival order of batch_skill_results produces identical reduced output."""
    postings = [_make_posting(f"ord-{i}", desc="SQL and Python") for i in range(6)]
    b0 = {
        "batch_index": 0,
        "postings": [{"posting_id": "ord-0", "skills": ["Python", "SQL"]}, {"posting_id": "ord-1", "skills": ["SQL"]}],
        "notes": ["note zero"],
    }
    b1 = {
        "batch_index": 1,
        "postings": [{"posting_id": "ord-2", "skills": ["Tableau"]}, {"posting_id": "ord-3", "skills": ["Python"]}],
        "notes": [],
    }
    b2 = {
        "batch_index": 2,
        "postings": [{"posting_id": "ord-4", "skills": ["SQL", "dbt"]}, {"posting_id": "ord-5", "skills": ["Excel"]}],
        "notes": ["note two"],
    }

    expected = merge_batch_skill_results(postings, [b0, b1, b2])
    shuffled_1 = merge_batch_skill_results(postings, [b2, b0, b1])
    shuffled_2 = merge_batch_skill_results(postings, [b1, b2, b0])

    assert shuffled_1 == expected
    assert shuffled_2 == expected


def test_200_or_fewer_postings_skips_extract_batch_node(monkeypatch):
    """4c: <= 200 postings route straight to analyse with zero extract_batch executions."""
    postings_200 = [_make_posting(f"s-{i}", desc="Requires SQL and Python.") for i in range(200)]

    seq_llm = _DeterministicMapReduceLLM()
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: seq_llm)
    expected_skills = analyze_skills(postings_200)

    graph_llm = _DeterministicMapReduceLLM()
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: graph_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: graph_llm)
    _install_search_postings(monkeypatch, postings_200)

    app = build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "send-200"}, "max_concurrency": get_max_parallel_batches()}

    executed_nodes: list[str] = []
    for update in app.stream({"request_raw": "Data Analyst, Bangalore"}, config=cfg, stream_mode="updates"):
        executed_nodes.extend(k for k in update.keys() if k != "__interrupt__")

    assert "extract_batch" not in executed_nodes
    assert "analyse" in executed_nodes
    state_vals = app.get_state(cfg).values
    assert state_vals["analysis"]["skills"]["by_skill"] == expected_skills["by_skill"]


def test_one_batch_llm_failure_uses_keyword_fallback_and_completes(monkeypatch):
    """4d: Failure in one parallel batch triggers keyword fallback for that batch only and finishes."""
    postings_450 = [
        _make_posting(
            f"f-{i}",
            title="Data Analyst",
            desc="Needs PostgreSQL and Power BI." if i == 205 else "Needs SQL.",
        )
        for i in range(450)
    ]

    llm = _DeterministicMapReduceLLM(fail_if_pid="f-205")
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)
    _install_search_postings(monkeypatch, postings_450)

    app = build_graph(checkpointer=MemorySaver())
    res = app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "send-fail-one-batch"}, "max_concurrency": get_max_parallel_batches()},
    )

    MarketBrief.model_validate(res["final_report"])
    assert any("keyword fallback" in note.lower() for note in res["run_notes"])
    by_skill = res["analysis"]["skills"]["by_skill"]
    # Batch 1 posting f-205 still got keyword matches despite LLM exception
    assert "f-205" in by_skill["PostgreSQL"]["posting_ids"]
    assert "f-205" in by_skill["Power BI"]["posting_ids"]
    # Batch 0 & 2 postings still got LLM skills ("dbt"/"Looker"/"Snowflake")
    assert "dbt" in by_skill or "Snowflake" in by_skill


def test_send_parallel_concurrency_bounded_by_max_parallel_batches(monkeypatch):
    """4e: Real concurrency (peak > 1) respects max_concurrency = MAX_PARALLEL_BATCHES."""
    monkeypatch.setattr(skill_analysis, "BATCH_SIZE", 20)
    monkeypatch.setenv("MAX_PARALLEL_BATCHES", "3")

    postings_100 = [_make_posting(f"c-{i}") for i in range(100)]  # 5 batches > 3 max_concurrency
    llm = _DeterministicMapReduceLLM(delay_seconds=0.06)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)
    _install_search_postings(monkeypatch, postings_100)

    app = build_graph(checkpointer=MemorySaver())
    max_conc = get_max_parallel_batches()
    assert max_conc == 3
    res = app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "send-conc-3"}, "max_concurrency": max_conc},
    )

    assert res["analysis"]["batches"] == 5
    assert llm.peak_skill_calls > 1
    assert llm.peak_skill_calls <= 3
    recorded_peak_default = llm.peak_skill_calls

    monkeypatch.setenv("MAX_PARALLEL_BATCHES", "2")
    llm_capped = _DeterministicMapReduceLLM(delay_seconds=0.05)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm_capped)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm_capped)
    app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "send-conc-2"}, "max_concurrency": get_max_parallel_batches()},
    )
    assert llm_capped.peak_skill_calls > 1
    assert llm_capped.peak_skill_calls <= 2
    print(f"RECORDED_PEAK_CONCURRENCY={recorded_peak_default} (capped_2={llm_capped.peak_skill_calls})")


@pytest.mark.parametrize("sample_name", ["clear_request", "ambiguous_request"])
def test_real_sample_postings_fanout_with_patched_batch_size_20(monkeypatch, sample_name):
    """4f: Patching BATCH_SIZE=20 triggers real Send fan-out on saved sample postings matching sequential."""
    postings = json.loads((SAMPLES_DIR / sample_name / "postings.json").read_text(encoding="utf-8"))
    is_ambiguous = sample_name == "ambiguous_request"
    role_str = "Software Engineer" if is_ambiguous else "Data Analyst"
    loc_str = "Austin, Texas" if is_ambiguous else "Bangalore"

    # Empty LLM skills = deterministic keyword extraction on real saved descriptions.
    class _KeywordOnlyLLM(_DeterministicMapReduceLLM):
        def with_structured_output(self, schema):
            if schema is IntakeParse:
                class _Intake:
                    def invoke(self, _msgs):
                        return IntakeParse(role=role_str, location=loc_str)

                return _Intake()
            if schema is ClarityAssessment:
                class _Clarity:
                    def invoke(self, _msgs):
                        return ClarityAssessment(is_clear=True, role=role_str, location=loc_str, questions=[])

                return _Clarity()
            if schema is SearchPlan:
                class _Plan:
                    def invoke(self, _msgs):
                        return SearchPlan(
                            country="us" if is_ambiguous else "in",
                            title_variants=[role_str],
                            location=loc_str,
                        )

                return _Plan()
            if schema is SkillExtractionBatch:
                class _Empty:
                    def invoke(self, _msgs):
                        return SkillExtractionBatch(items=[])

                return _Empty()
            return super().with_structured_output(schema)

    seq_llm = _KeywordOnlyLLM()
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: seq_llm)
    single_batch = analyze_skills(postings)
    assert single_batch["batches"] == 1

    # Now patch BATCH_SIZE=20 so the graph routes via Send("extract_batch", ...)
    monkeypatch.setattr(skill_analysis, "BATCH_SIZE", 20)
    graph_llm = _KeywordOnlyLLM()
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: graph_llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: graph_llm)
    _install_search_postings(monkeypatch, postings)

    app = build_graph(checkpointer=MemorySaver())
    cfg = {
        "configurable": {"thread_id": f"send-replay-{sample_name}"},
        "max_concurrency": get_max_parallel_batches(),
    }
    executed_nodes: list[str] = []
    for update in app.stream({"request_raw": f"{role_str}, {loc_str}"}, config=cfg, stream_mode="updates"):
        executed_nodes.extend(k for k in update.keys() if k != "__interrupt__")

    expected_batches = (len(postings) + 19) // 20
    assert executed_nodes.count("extract_batch") == expected_batches

    final_vals = app.get_state(cfg).values
    assert final_vals["analysis"]["batches"] == expected_batches
    assert final_vals["analysis"]["skills"]["by_skill"] == single_batch["by_skill"]
    assert final_vals["analysis"]["skills"]["skills"] == single_batch["skills"]


def test_ambiguous_with_approve_plan_resumes_same_thread_then_fans_out(monkeypatch):
    """4g: Clarification pause + plan_approval pause resume on one thread_id and still fan out >200."""
    postings_450 = [
        _make_posting(f"h-{i}", title="Software Engineer", desc="Python, React, and AWS.")
        for i in range(450)
    ]
    llm = _DeterministicMapReduceLLM(ambiguous=True)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)
    _install_search_postings(monkeypatch, postings_450)

    app = build_graph(checkpointer=MemorySaver())
    cfg = {
        "configurable": {"thread_id": "dual-pause-then-send"},
        "max_concurrency": get_max_parallel_batches(),
    }

    p1 = app.invoke({"request_raw": "Engineer, Texas", "approve_plan": True}, config=cfg)
    assert p1["__interrupt__"][0].value["kind"] == "clarification"

    p2 = app.invoke(Command(resume=["Software Engineer", "Austin"]), config=cfg)
    assert p2["__interrupt__"][0].value["kind"] == "plan_approval"

    final = app.invoke(Command(resume={"action": "approve"}), config=cfg)
    assert "__interrupt__" not in final
    assert final["analysis"]["batches"] == 3
    assert final["batch_skill_results"] == []
    assert any("3 parallel batches (Send API)" in n for n in final["run_notes"])
    MarketBrief.model_validate(final["final_report"])
