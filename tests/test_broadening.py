"""Offline tests for bounded search broadening and data_limited handling."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver

import app.graph.nodes as graph_nodes
import app.services.skill_analysis as skill_analysis
from app.config import MIN_POSTINGS
from app.graph.workflow import build_graph
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import BriefNarrative
from app.schemas.search_plan import SearchPlan
from app.services.skill_analysis import SkillExtractionBatch


class _FakeStructured:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, messages):
        return self._fn(messages)


class _FakeLLM:
    def __init__(self, role: str, location: str, seniority: str | None = None, work_mode: str | None = None):
        self._role = role
        self._location = location
        self._seniority = seniority
        self._work_mode = work_mode

    def with_structured_output(self, schema):
        if schema is IntakeParse:
            return _FakeStructured(
                lambda _m: IntakeParse(
                    role=self._role,
                    location=self._location,
                    seniority=self._seniority,
                    work_mode=self._work_mode,
                )
            )
        if schema is ClarityAssessment:
            return _FakeStructured(
                lambda _m: ClarityAssessment(
                    is_clear=True,
                    role=self._role,
                    location=self._location,
                    seniority=self._seniority,
                    work_mode=self._work_mode,
                    questions=[],
                )
            )
        if schema is SearchPlan:
            return _FakeStructured(
                lambda _m: SearchPlan(
                    country="in",
                    title_variants=[
                        f"{self._seniority or ''} {self._role} {self._work_mode or ''}".strip(),
                        f"{self._role} Specialist",
                        f"{self._role} Lead",
                    ],
                    location=self._location,
                    seniority=self._seniority,
                    work_mode=self._work_mode,
                )
            )
        if schema is SkillExtractionBatch:
            return _FakeStructured(lambda _m: SkillExtractionBatch(items=[]))
        if schema is BriefNarrative:
            return _FakeStructured(lambda _m: (_ for _ in ()).throw(RuntimeError("use template fallback")))
        raise AssertionError(f"Unexpected schema: {schema}")

    def bind_tools(self, _tools):
        # Return empty tool calls to force deterministic variant loop using updated plan.
        class _NoTools:
            def invoke(self, _m):
                from langchain_core.messages import AIMessage

                return AIMessage(content="", tool_calls=[])

        return _NoTools()


@pytest.fixture(autouse=True)
def _offline_skill_llm(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(
        skill_analysis,
        "get_llm",
        lambda: _FakeLLM(role="Data Analyst", location="Bangalore"),
    )


def test_insufficient_results_broaden_twice_and_set_data_limited(monkeypatch):
    """Insufficient postings loop exactly twice, broadening variants/days then location."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(
            role="Quantum Cryptography Engineer",
            location="Pune",
            seniority="Senior",
            work_mode="remote",
        ),
    )

    seen_calls: list[dict] = []

    class _LowYieldSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            seen_calls.append(dict(args))
            # Return 2 distinct postings per round (plus 1 overlapping duplicate across rounds).
            idx = len(seen_calls)
            return {
                "ok": True,
                "total_count": 3,
                "returned_count": 2,
                "skipped_malformed": 0,
                "postings": [
                    {
                        "id": "overlap-id",
                        "title": "Quantum Cryptography Engineer",
                        "company": "OverlapCo",
                        "location": args["where"],
                    },
                    {
                        "id": f"unique-{idx}",
                        "title": args["what"],
                        "company": f"Co-{idx}",
                        "location": args["where"],
                    },
                ],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _LowYieldSearchTool())

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "broaden-low"}}
    broaden_plans: list[dict] = []
    visited: list[str] = []
    final_state: dict = {}

    for update in app.stream(
        {"request_raw": "Senior Quantum Cryptography Engineer in Pune remote"},
        config=config,
        stream_mode="updates",
    ):
        for node_name, payload in update.items():
            visited.append(node_name)
            if node_name == "broaden_search":
                broaden_plans.append(dict(payload["search_plan"]))
            for k, v in payload.items():
                if k == "run_notes":
                    final_state.setdefault("run_notes", []).extend(v)
                else:
                    final_state[k] = v

    assert final_state["retry_count"] == 2
    assert visited.count("broaden_search") == 2
    assert visited.count("clean_dedupe") == 3
    assert visited.count("analyse") == 1
    assert final_state["data_limited"] is True
    assert final_state["relevant_count"] < MIN_POSTINGS
    assert any("directional" in n.lower() for n in final_state["dataset_notes"])

    # Round 1 drops seniority/work_mode and raises max_days_old to 60.
    r1_plan = broaden_plans[0]
    assert r1_plan["broadening_level"] == 1
    assert r1_plan["max_days_old"] == 60
    r1_joined = " ".join(r1_plan["title_variants"]).lower()
    assert "senior" not in r1_joined
    assert "remote" not in r1_joined

    # Round 2 widens location (Pune -> Maharashtra) and raises max_days_old to 90.
    r2_plan = broaden_plans[1]
    assert r2_plan["broadening_level"] == 2
    assert r2_plan["location"] == "Maharashtra"
    assert r2_plan["max_days_old"] == 90

    # Overlapping posting across rounds was deduplicated against accumulated state.
    overlap_matches = [p for p in final_state["postings"] if p["id"] == "overlap-id"]
    assert len(overlap_matches) == 1


def test_zero_results_ends_gracefully_with_data_limited(monkeypatch):
    """Zero results still completes to END with data_limited=True and no fabricated postings."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(role="Quantum Cryptography Engineer", location="Pune"),
    )

    class _EmptySearchTool:
        name = "search_jobs"

        def invoke(self, _args):
            return {
                "ok": True,
                "total_count": 0,
                "returned_count": 0,
                "skipped_malformed": 0,
                "postings": [],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _EmptySearchTool())

    app = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {"request_raw": "Quantum Cryptography Engineer, Pune"},
        config={"configurable": {"thread_id": "broaden-zero"}},
    )

    assert result["retry_count"] == 2
    assert result["relevant_count"] == 0
    assert result["postings"] == []
    assert result["data_limited"] is True
    assert any("no relevant postings found" in n.lower() for n in result["dataset_notes"])
    assert result["final_report"]["rendered"] is True


def test_sufficient_results_never_broadens(monkeypatch):
    """When relevant_count >= MIN_POSTINGS on pass 1, broaden_search is never invoked."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(role="Data Analyst", location="Bangalore"),
    )
    counter = {"n": 0}

    class _RichSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            counter["n"] += 1
            batch = [
                {
                    "id": f"rich-{counter['n']}-{i}",
                    "title": args["what"],
                    "company": f"RichCo-{counter['n']}-{i}",
                    "location": args["where"],
                    "created": "2026-12-01T00:00:00Z",
                }
                for i in range(15)
            ]
            return {
                "ok": True,
                "total_count": 200,
                "returned_count": len(batch),
                "skipped_malformed": 0,
                "postings": batch,
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _RichSearchTool())

    app = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "broaden-rich"}},
    )

    assert result["retry_count"] == 0
    assert result["data_limited"] is False
    assert result["dataset_notes"] == []
    assert result["relevant_count"] >= MIN_POSTINGS
    assert result["final_report"]["rendered"] is True


def test_broadening_refetch_dedupes_against_accumulated_postings(monkeypatch):
    """Postings re-fetched across broadening rounds do not inflate relevant_count."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(role="Quantum Cryptography Engineer", location="Pune"),
    )

    # Every call returns the exact same 3 postings across all 3 fetch/clean rounds.
    shared_postings = [
        {
            "id": f"dup-{i}",
            "title": "Quantum Cryptography Engineer",
            "company": f"Lab-{i}",
            "location": "Pune",
            "created": "2026-12-01T00:00:00Z",
        }
        for i in range(3)
    ]

    class _RepeatingSearchTool:
        name = "search_jobs"

        def invoke(self, _args):
            return {
                "ok": True,
                "total_count": 3,
                "returned_count": 3,
                "skipped_malformed": 0,
                "postings": [dict(p) for p in shared_postings],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _RepeatingSearchTool())

    app = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {"request_raw": "Quantum Cryptography Engineer, Pune"},
        config={"configurable": {"thread_id": "broaden-dedupe-accum"}},
    )

    assert result["retry_count"] == 2
    assert result["unique_count"] == 3
    assert result["relevant_count"] == 3
    assert len(result["postings"]) == 3
