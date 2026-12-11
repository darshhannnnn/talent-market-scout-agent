"""Offline routing tests for the Talent Market Scout graph skeleton."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import app.graph.nodes as graph_nodes
from app.config import MIN_POSTINGS
from app.graph.workflow import build_graph


@pytest.fixture(autouse=True)
def _offline_heuristic_llm(monkeypatch):
    """Keep routing tests offline by forcing deterministic fallback instead of live LLM calls."""

    def _offline():
        raise RuntimeError("offline routing test")

    monkeypatch.setattr(graph_nodes, "get_llm", _offline)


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
    monkeypatch.setattr(graph_nodes, "STUB_POSTING_COUNT", MIN_POSTINGS)
    visited, state = _run_and_trace("Data Analyst, Bangalore")

    assert "clarify" not in visited
    assert "plan_search" in visited
    assert state["role"] == "Data Analyst"
    assert state["location"] == "Bangalore"
    assert state["clarification_questions"] == []


def test_ambiguous_request_routes_to_clarify_with_questions(monkeypatch):
    """(b) 'Engineer, Texas' routes to clarify and sets 1-3 clarification questions."""
    monkeypatch.setattr(graph_nodes, "STUB_POSTING_COUNT", MIN_POSTINGS)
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
    monkeypatch.setattr(graph_nodes, "STUB_POSTING_COUNT", 5)
    visited, state = _run_and_trace("Data Analyst, Bangalore")

    assert state["retry_count"] == 2
    assert visited.count("broaden_search") == 2
    assert visited.count("fetch_postings") == 3
    assert visited.count("clean_dedupe") == 3
    assert visited.count("analyse") == 1
    assert visited[-1] == "render_outputs"


def test_sufficient_postings_goes_straight_to_analyse(monkeypatch):
    """(d) Postings >= MIN_POSTINGS skips broaden_search and goes straight to analyse."""
    monkeypatch.setattr(graph_nodes, "STUB_POSTING_COUNT", MIN_POSTINGS + 5)
    visited, state = _run_and_trace("Data Analyst, Bangalore")

    assert state["retry_count"] == 0
    assert "broaden_search" not in visited
    assert visited.count("fetch_postings") == 1
    assert visited.count("analyse") == 1
    assert state["final_report"]["rendered"] is True
