"""Offline human-in-the-loop (HITL) tests using a mocked LLM and MemorySaver."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import app.graph.nodes as graph_nodes
import app.services.skill_analysis as skill_analysis
from app.config import MIN_POSTINGS
from app.graph.workflow import build_graph
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import BriefNarrative
from app.schemas.search_plan import SearchPlan
from app.services.skill_analysis import SkillExtractionBatch


class _FakeStructuredRunnable:
    """Minimal runnable mimicking ChatGoogleGenerativeAI.with_structured_output."""

    def __init__(self, handler):
        self._handler = handler

    def invoke(self, messages):
        return self._handler(messages)


class _FakeToolBoundRunnable:
    """Minimal runnable mimicking ChatGoogleGenerativeAI.bind_tools([search_jobs])."""

    def invoke(self, messages):
        if any(getattr(m, "type", None) == "tool" for m in messages):
            return AIMessage(content="Done.", tool_calls=[])
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {"what": "Role", "where": "City", "country": "in", "page": 1},
                    "id": "fake-call-1",
                    "type": "tool_call",
                }
            ],
        )


def _default_fake_intake(messages) -> IntakeParse:
    """Extract raw request text and apply simple comma parsing for existing HITL tests."""
    content = messages[-1].content
    raw = content.split("Request:", 1)[-1].strip().strip("'\"")
    if "," in raw:
        role_part, loc_part = raw.split(",", 1)
        return IntakeParse(role=role_part.strip() or None, location=loc_part.strip() or None)
    return IntakeParse(role=raw or None, location=None)


def _default_fake_plan(_messages) -> SearchPlan:
    return SearchPlan(
        country="in",
        title_variants=["Data Analyst", "BI Analyst", "SQL Analyst"],
        location="Bangalore",
    )


class _FakeLLM:
    """Fake LLM returning IntakeParse, ClarityAssessment, SearchPlan, or tool calls offline."""

    def __init__(self, handler, intake_handler=None, plan_handler=None):
        self._handler = handler
        self._intake_handler = intake_handler or _default_fake_intake
        self._plan_handler = plan_handler or _default_fake_plan

    def with_structured_output(self, schema):
        if schema is IntakeParse:
            return _FakeStructuredRunnable(self._intake_handler)
        if schema is SearchPlan:
            return _FakeStructuredRunnable(self._plan_handler)
        if schema is SkillExtractionBatch:
            return _FakeStructuredRunnable(lambda _m: SkillExtractionBatch(items=[]))
        if schema is BriefNarrative:
            return _FakeStructuredRunnable(lambda _m: (_ for _ in ()).throw(RuntimeError("use template fallback")))
        assert schema is ClarityAssessment
        return _FakeStructuredRunnable(self._handler)

    def bind_tools(self, _tools):
        return _FakeToolBoundRunnable()


@pytest.fixture(autouse=True)
def _offline_search_tool(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            role_title = args.get("what", "Role")
            batch = [
                {
                    "id": f"hitl-{i}",
                    "title": role_title,
                    "company": f"MockCo-{i}",
                    "location": args.get("where", "City"),
                }
                for i in range(MIN_POSTINGS)
            ]
            return {
                "ok": True,
                "total_count": MIN_POSTINGS,
                "returned_count": len(batch),
                "skipped_malformed": 0,
                "postings": batch,
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())
    monkeypatch.setattr(
        skill_analysis,
        "get_llm",
        lambda: _FakeLLM(lambda _m: ClarityAssessment(is_clear=True)),
    )


def test_clear_request_never_pauses(monkeypatch):
    """(a) A clear request completes without triggering an interrupt."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(
            lambda msgs: ClarityAssessment(
                is_clear=True,
                role="Data Analyst",
                location="Bangalore",
                currency="INR",
                questions=[],
            )
        ),
    )

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-clear"}}
    result = app.invoke({"request_raw": "Data Analyst, Bangalore"}, config=config)

    assert "__interrupt__" not in result
    assert result["role"] == "Data Analyst"
    assert result["location"] == "Bangalore"
    assert result["clarification_round"] == 0
    assert result["final_report"]["rendered"] is True


def test_ambiguous_request_pauses_with_questions(monkeypatch):
    """(b) An ambiguous request pauses with 1-3 questions in the interrupt payload."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(
            lambda msgs: ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=[
                    "Which engineering discipline (e.g., Software, Data, Mechanical)?",
                    "Which city or metro in Texas (e.g., Austin, Dallas) or remote?",
                ],
            )
        ),
    )

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-ambig"}}
    result = app.invoke({"request_raw": "Engineer, Texas"}, config=config)

    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert isinstance(payload, dict)
    assert 1 <= len(payload["questions"]) <= 3


def test_resume_same_thread_updates_fields_and_preserves_raw(monkeypatch):
    """(c) Resuming on same thread_id preserves request_raw, stores answers, and updates fields."""
    responses = iter(
        [
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=[
                    "What engineering specialty?",
                    "Which city in Texas?",
                ],
            ),
            ClarityAssessment(
                is_clear=True,
                role="Backend Software Engineer",
                location="Austin, Texas",
                seniority="Senior",
                work_mode="hybrid",
                currency="USD",
                questions=[],
            ),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _FakeLLM(lambda msgs: next(responses)))

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-resume-ok"}}
    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused

    resumed = app.invoke(
        Command(resume=["Senior Backend Software Engineer", "Austin, hybrid"]),
        config=config,
    )

    assert "__interrupt__" not in resumed
    assert resumed["request_raw"] == "Engineer, Texas"
    assert resumed["clarification_answers"] == [
        "Senior Backend Software Engineer",
        "Austin, hybrid",
    ]
    assert resumed["role"] == "Backend Software Engineer"
    assert resumed["location"] == "Austin, Texas"
    assert resumed["seniority"] == "Senior"
    assert resumed["work_mode"] == "hybrid"
    assert resumed["currency"] == "USD"
    assert resumed["clarification_round"] == 1
    assert resumed["final_report"]["rendered"] is True


def test_vague_answers_trigger_second_round_then_assumptions(monkeypatch):
    """(d) Vague answer 1 triggers round 2; vague answer 2 proceeds with assumptions in run_notes."""
    responses = iter(
        [
            # assess_clarity
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["What specialization?", "Which city in Texas?"],
            ),
            # clarify round 1 (still vague)
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["Please name a concrete engineering role and city in Texas."],
            ),
            # clarify round 2 (still vague)
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["Still missing specific role and city."],
            ),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _FakeLLM(lambda msgs: next(responses)))

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-vague-2"}}

    pause1 = app.invoke({"request_raw": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in pause1

    pause2 = app.invoke(Command(resume=["tech stuff", "somewhere in Texas"]), config=config)
    assert "__interrupt__" in pause2
    assert len(pause2["__interrupt__"][0].value["questions"]) == 1

    final = app.invoke(Command(resume=["anything works"]), config=config)
    assert "__interrupt__" not in final
    assert final["clarification_round"] == 2
    assert final["role"] == "Software Engineer"
    assert final["clarification_answers"] == [
        "tech stuff",
        "somewhere in Texas",
        "anything works",
    ]
    assert any("assumptions" in note.lower() for note in final["run_notes"])
    assert final["final_report"]["rendered"] is True


def test_resume_different_thread_id_does_not_continue_paused_run(monkeypatch):
    """(e) Resuming with a different thread_id does not continue the paused thread."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(
            lambda msgs: ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["What engineering specialty and city?"],
            )
        ),
    )

    app = build_graph(checkpointer=MemorySaver())
    paused_cfg = {"configurable": {"thread_id": "thread-original"}}
    other_cfg = {"configurable": {"thread_id": "thread-wrong"}}

    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=paused_cfg)
    assert "__interrupt__" in paused

    other_result = app.invoke(
        Command(resume=["Backend Engineer, Austin"]),
        config=other_cfg,
    )

    # Original thread remains paused at clarify; wrong thread never completed the run.
    original_snapshot = app.get_state(paused_cfg)
    assert original_snapshot.next == ("clarify",)
    assert "final_report" not in other_result
    assert other_result.get("request_raw") is None


def test_assess_clarity_falls_back_when_llm_fails(monkeypatch):
    """Fallback deterministic heuristic runs and logs failure in run_notes if LLM errors."""

    def _boom():
        raise RuntimeError("simulated LLM outage")

    monkeypatch.setattr(graph_nodes, "get_llm", _boom)

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-fallback"}}
    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=config)

    assert "__interrupt__" in paused
    assert 1 <= len(paused["__interrupt__"][0].value["questions"]) <= 3
    snapshot = app.get_state(config)
    assert any("fallback" in note.lower() for note in snapshot.values["run_notes"])


def test_conflicting_answer_logs_conflict_and_uses_latest_answer(monkeypatch):
    """(a) Conflicting answer (Mumbai for Texas) records conflict in run_notes and uses latest answer."""
    responses = iter(
        [
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["What engineering discipline?", "Which city in Texas?"],
            ),
            ClarityAssessment(
                is_clear=True,
                role="Software Engineer",
                location="Mumbai",
                has_conflict=True,
                conflicts=["Location changed from 'Texas' (US) to 'Mumbai' (India)"],
                questions=[],
            ),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _FakeLLM(lambda msgs: next(responses)))

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-conflict"}}
    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused

    resumed = app.invoke(Command(resume=["Software", "mumbai"]), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["clarification_round"] == 1
    assert resumed["location"] == "Mumbai"
    assert resumed["role"] == "Software Engineer"
    conflict_notes = [n for n in resumed["run_notes"] if "clarify conflict detected" in n.lower()]
    assert len(conflict_notes) == 1
    assert "Texas" in conflict_notes[0]
    assert "Mumbai" in conflict_notes[0]


def test_consistent_answer_produces_no_conflict_note(monkeypatch):
    """(b) A consistent answer (Austin for Texas) produces no conflict entry in run_notes."""
    responses = iter(
        [
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["What engineering discipline?", "Which city in Texas?"],
            ),
            ClarityAssessment(
                is_clear=True,
                role="Software Engineer",
                location="Austin, Texas",
                has_conflict=False,
                conflicts=[],
                questions=[],
            ),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _FakeLLM(lambda msgs: next(responses)))

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-consistent"}}
    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused

    resumed = app.invoke(Command(resume=["Software", "Austin"]), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["location"] == "Austin, Texas"
    assert not any("conflict" in n.lower() for n in resumed["run_notes"])


def test_work_mode_remote_lands_in_state(monkeypatch):
    """(c) work_mode 'remote' extracted during clarification lands in state."""
    responses = iter(
        [
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["What engineering discipline?", "Which city in Texas?", "Work mode?"],
            ),
            ClarityAssessment(
                is_clear=True,
                role="Software Engineer",
                location="Austin, Texas",
                work_mode="remote",
                seniority="Senior",
                currency="USD",
                has_conflict=False,
                conflicts=[],
                questions=[],
            ),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _FakeLLM(lambda msgs: next(responses)))

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-work-mode"}}
    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused

    resumed = app.invoke(Command(resume=["Software", "Austin", "remote"]), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["work_mode"] == "remote"
    assert resumed["seniority"] == "Senior"
    assert resumed["currency"] == "USD"


def test_natural_language_intake_skips_clarification(monkeypatch):
    """5(a) 'data analyst in Pune' parses to role='data analyst', location='Pune', skips clarify."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(
            lambda msgs: ClarityAssessment(
                is_clear=True,
                role="data analyst",
                location="Pune",
                questions=[],
            ),
            intake_handler=lambda msgs: IntakeParse(
                role="data analyst",
                location="Pune",
            ),
        ),
    )

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-pune"}}
    result = app.invoke({"request_raw": "data analyst in Pune"}, config=config)

    assert "__interrupt__" not in result
    assert result["role"] == "data analyst"
    assert result["location"] == "Pune"
    assert result["clarification_round"] == 0
    assert result["final_report"]["rendered"] is True


def test_missing_location_triggers_clarification(monkeypatch):
    """5(b) A request with no location triggers clarification even if role is specific."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(
            lambda msgs: ClarityAssessment(
                is_clear=True,  # Guard must still force clarification when location is None
                role="Data Analyst",
                location=None,
                questions=[],
            ),
            intake_handler=lambda msgs: IntakeParse(role="Data Analyst", location=None),
        ),
    )

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-no-loc"}}
    paused = app.invoke({"request_raw": "Data Analyst"}, config=config)

    assert "__interrupt__" in paused
    questions = paused["__interrupt__"][0].value["questions"]
    assert 1 <= len(questions) <= 3


def test_intake_falls_back_to_comma_split_when_llm_fails(monkeypatch):
    """5(c) Intake falls back to comma split when LLM fails and records fallback in run_notes."""

    def _boom():
        raise RuntimeError("simulated intake outage")

    monkeypatch.setattr(graph_nodes, "get_llm", _boom)

    out = graph_nodes.intake({"request_raw": "Data Analyst, Pune"})

    assert out["role"] == "Data Analyst"
    assert out["location"] == "Pune"
    assert any("fallback" in note.lower() for note in out["run_notes"])


def test_location_validator_strips_work_mode_from_mumbai_remote(monkeypatch):
    """5(d) Answer 'mumbai, remote' yields location='Mumbai' and work_mode='remote'."""
    responses = iter(
        [
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["What engineering discipline?", "Which city or remote?"],
            ),
            # Simulate LLM leaking 'Remote' into location; validator must strip it cleanly.
            ClarityAssessment(
                is_clear=True,
                role="Software Engineer",
                location="Mumbai, Remote",
                work_mode=None,
                has_conflict=True,
                conflicts=["Location changed from Texas to Mumbai"],
                questions=[],
            ),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _FakeLLM(lambda msgs: next(responses)))

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-mumbai-remote"}}
    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused

    resumed = app.invoke(Command(resume=["Software", "mumbai, remote"]), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["location"] == "Mumbai"
    assert resumed["work_mode"] == "remote"


def test_clarify_node_has_no_side_effects_before_interrupt(monkeypatch):
    """Resuming clarify re-runs from top with zero LLM calls or writes before interrupt()."""
    clarity_calls: list[str] = []

    def _counting_clarity_handler(messages):
        clarity_calls.append(messages[-1].content)
        if len(clarity_calls) == 1:
            return ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["What specialization?", "Which city?"],
            )
        return ClarityAssessment(
            is_clear=True,
            role="Software Engineer",
            location="Austin",
            questions=[],
        )

    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(_counting_clarity_handler),
    )

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-idempotent-clarify"}}
    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=config)

    assert "__interrupt__" in paused
    # Before resume: only assess_clarity invoked ClarityAssessment once; clarify did not call LLM.
    assert len(clarity_calls) == 1
    snapshot = app.get_state(config)
    assert snapshot.values.get("clarification_answers") is None
    assert snapshot.values.get("clarification_round") == 0

    resumed = app.invoke(Command(resume=["Software Engineer", "Austin"]), config=config)

    assert "__interrupt__" not in resumed
    # After resume: clarify called ClarityAssessment exactly once (total = 2), no duplicate writes.
    assert len(clarity_calls) == 2
    assert resumed["clarification_answers"] == ["Software Engineer", "Austin"]
    assert resumed["clarification_round"] == 1
    assert sum(1 for n in resumed["run_notes"] if n.startswith("clarify (round 1):")) == 1


def test_city_answer_in_state_is_qualified_and_used_in_plan_search(monkeypatch):
    """'Engineer, Texas' + 'austin' resolves to 'Austin, Texas', logs in run_notes, and feeds plan_search."""
    responses = iter(
        [
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["What specialization?", "Which city in Texas?"],
            ),
            ClarityAssessment(
                is_clear=True,
                role="Software Engineer",
                location="austin",
                has_conflict=False,
                conflicts=[],
                questions=[],
            ),
        ]
    )
    seen_plan_prompts: list[str] = []

    def _plan_handler(messages):
        seen_plan_prompts.append(messages[-1].content)
        return SearchPlan(
            country="us",
            title_variants=["Software Engineer", "Backend Engineer", "Full Stack Engineer"],
            location="Austin",  # Simulate LLM omitting ', Texas'; node must preserve qualified state location.
        )

    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeLLM(lambda msgs: next(responses), plan_handler=_plan_handler),
    )

    app = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-qualify-austin"}}
    paused = app.invoke({"request_raw": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused

    resumed = app.invoke(Command(resume=["Software Engineer", "austin"]), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["location"] == "Austin, Texas"
    assert any(
        n.startswith("plan_search:") and "'Austin, Texas'" in n
        for n in resumed["run_notes"]
    )
    assert any("Austin, Texas" in p for p in seen_plan_prompts)
    assert any("clarify resolved:" in note and "Austin, Texas" in note for note in resumed["run_notes"])
    assert not any("conflict" in note.lower() for note in resumed["run_notes"])
