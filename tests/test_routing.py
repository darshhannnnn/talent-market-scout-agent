"""Offline routing tests for the Talent Market Scout graph skeleton."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import app.graph.nodes as graph_nodes
import app.services.skill_analysis as skill_analysis
from app.config import MIN_POSTINGS
from app.graph.workflow import build_graph


@pytest.fixture(autouse=True)
def _offline_routing_mocks(monkeypatch, tmp_path):
    """Keep routing tests offline by mocking LLM calls and search_jobs."""
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")

    def _offline():
        raise RuntimeError("offline routing test")

    monkeypatch.setattr(graph_nodes, "get_llm", _offline)
    monkeypatch.setattr(skill_analysis, "get_llm", _offline)


def _mock_search_tool(monkeypatch, per_call_count: int) -> None:
    """Replace search_jobs with an offline deterministic fake returning per_call_count postings."""
    counter = {"n": 0}

    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            counter["n"] += 1
            batch = [
                {
                    "id": f"mock-{counter['n']}-{i}",
                    "title": args.get("what", "Role"),
                    "company": f"MockCo-{counter['n']}-{i}",
                    "location": args.get("where", "City"),
                }
                for i in range(per_call_count)
            ]
            return {
                "ok": True,
                "total_count": per_call_count,
                "returned_count": len(batch),
                "skipped_malformed": 0,
                "postings": batch,
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())


def _run_and_trace(request_raw: str, resume_answers: list[str] | None = None) -> tuple[list[str], dict]:
    """Stream graph updates for a raw request and return visited node names and merged state."""
    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": f"routing-{request_raw}"}}
    visited: list[str] = []
    merged: dict = {"request_raw": request_raw}

    def _consume(payload):
        saw_interrupt = False
        for update in app.stream(payload, config=config, stream_mode="updates"):
            if "__interrupt__" in update:
                saw_interrupt = True
                continue
            for node_name, node_payload in update.items():
                visited.append(node_name)
                for key, value in node_payload.items():
                    if key == "run_notes":
                        merged.setdefault("run_notes", []).extend(value)
                    else:
                        merged[key] = value
        return saw_interrupt

    interrupted = _consume({"request_raw": request_raw})
    if interrupted and resume_answers is not None:
        _consume(Command(resume=resume_answers))
    return visited, merged


def test_clear_request_skips_clarify(monkeypatch):
    """(a) 'Data Analyst, Bangalore' is clear and skips the clarify node."""
    _mock_search_tool(monkeypatch, per_call_count=12)
    visited, state = _run_and_trace("Data Analyst, Bangalore")

    assert "clarify" not in visited
    assert "plan_search" in visited
    assert state["role"] == "Data Analyst"
    assert state["location"] == "Bangalore"
    assert state["clarification_questions"] == []


def test_ambiguous_request_routes_to_clarify_with_questions(monkeypatch):
    """(b) 'Engineer, Texas' routes to clarify and sets 1-3 clarification questions."""
    _mock_search_tool(monkeypatch, per_call_count=12)
    visited, state = _run_and_trace(
        "Engineer, Texas",
        resume_answers=["Software Engineer, Austin"],
    )

    assert "clarify" in visited
    assert visited.index("assess_clarity") < visited.index("clarify") < visited.index("plan_search")
    assert len(state["clarification_answers"]) >= 1
    assert state["role"] == "Software Engineer"
    assert state["location"] == "Austin"


def test_insufficient_postings_loops_twice_then_analyses(monkeypatch):
    """(c) Postings < MIN_POSTINGS loops through broaden_search twice, then analyses."""
    _mock_search_tool(monkeypatch, per_call_count=1)  # 3 variants * 1 = 3 per pass -> 9 total < 30
    visited, state = _run_and_trace("Data Analyst, Bangalore")

    assert state["retry_count"] == 2
    assert visited.count("broaden_search") == 2
    assert visited.count("fetch_postings") == 3
    assert visited.count("clean_dedupe") == 3
    assert visited.count("analyse") == 1
    assert visited[-1] == "render_outputs"


def test_sufficient_postings_goes_straight_to_analyse(monkeypatch):
    """(d) Postings >= MIN_POSTINGS skips broaden_search and goes straight to analyse."""
    _mock_search_tool(monkeypatch, per_call_count=MIN_POSTINGS)
    visited, state = _run_and_trace("Data Analyst, Bangalore")

    assert state["retry_count"] == 0
    assert "broaden_search" not in visited
    assert visited.count("fetch_postings") == 1
    assert visited.count("analyse") == 1
    assert state["final_report"]["rendered"] is True
