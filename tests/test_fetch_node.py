"""Offline tests for plan_search and LLM tool-calling fetch_postings."""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

import app.graph.nodes as graph_nodes
from app.schemas.search_plan import SearchPlan


class _FakeToolCallingLLM:
    """Fake LLM implementing bind_tools() and scripted AIMessage responses."""

    def __init__(self, responses: list[AIMessage]):
        self._responses = list(responses)
        self.seen_messages: list[list] = []

    def bind_tools(self, tools):
        assert any(getattr(t, "name", None) == "search_jobs" for t in tools)
        return self

    def invoke(self, messages):
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


class _FakeStructuredPlanLLM:
    def __init__(self, plan: SearchPlan):
        self._plan = plan

    def with_structured_output(self, schema):
        assert schema is SearchPlan
        return self

    def invoke(self, _messages):
        return self._plan


def test_fetch_postings_executes_llm_tool_calls_and_collects_tool_results(monkeypatch):
    """LLM tool call triggers search_jobs; postings come strictly from tool output."""
    fake_llm = _FakeToolCallingLLM(
        [
            AIMessage(
                content="I will search for Data Analyst in Bangalore.",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": "Data Analyst",
                            "where": "Bangalore",
                            "country": "in",
                            "page": 1,
                            "results_per_page": 50,
                        },
                        "id": "tc-1",
                        "type": "tool_call",
                    }
                ],
            ),
            # LLM text tries to claim fake jobs, which must be ignored.
            AIMessage(content="Found fake posting: CEO at Nowhere", tool_calls=[]),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)

    tool_calls_seen: list[dict] = []

    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            tool_calls_seen.append(dict(args))
            return {
                "ok": True,
                "total_count": 120,
                "returned_count": 2,
                "skipped_malformed": 0,
                "postings": [
                    {"id": "real-1", "title": "Data Analyst", "company": "Alpha"},
                    {"id": "real-2", "title": "Senior Data Analyst", "company": "Beta"},
                ],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())

    out = graph_nodes.fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "search_plan": {
                "country": "in",
                "title_variants": ["Data Analyst", "BI Analyst", "SQL Analyst"],
                "location": "Bangalore",
                "max_days_old": 30,
                "target_postings": 100,
            },
        }
    )

    assert len(tool_calls_seen) == 1
    assert tool_calls_seen[0]["what"] == "Data Analyst"
    assert out["fetched_count"] == 2
    assert [p["id"] for p in out["postings"]] == ["real-1", "real-2"]
    assert any(isinstance(m, ToolMessage) for m in fake_llm.seen_messages[1])


def test_fetch_postings_fallback_when_llm_requests_no_tools(monkeypatch):
    """If LLM emits zero tool calls, fallback iterates over title_variants and notes it."""
    fake_llm = _FakeToolCallingLLM([AIMessage(content="No tools needed.", tool_calls=[])])
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)

    called_whats: list[str] = []

    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            called_whats.append(args["what"])
            return {
                "ok": True,
                "total_count": 1,
                "returned_count": 1,
                "skipped_malformed": 0,
                "postings": [{"id": f"fb-{len(called_whats)}", "title": args["what"]}],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())

    out = graph_nodes.fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Pune",
            "search_plan": {
                "country": "in",
                "title_variants": ["Data Analyst", "BI Analyst", "Reporting Analyst"],
                "location": "Pune",
                "target_postings": 100,
            },
        }
    )

    assert called_whats == ["Data Analyst", "BI Analyst", "Reporting Analyst"]
    assert out["fetched_count"] == 3
    assert any("fallback" in n.lower() for n in out["run_notes"])


def test_fetch_postings_accumulates_across_broaden_rounds(monkeypatch):
    """Later fetch_postings calls append to existing postings rather than overwriting."""
    fake_llm = _FakeToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1},
                        "id": "tc-acc",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Done.", tool_calls=[]),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)

    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            return {
                "ok": True,
                "total_count": 1,
                "returned_count": 1,
                "skipped_malformed": 0,
                "postings": [{"id": "round2-1", "title": "Data Analyst"}],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())

    out = graph_nodes.fetch_postings(
        {
            "postings": [{"id": "round1-1", "title": "BI Analyst"}],
            "search_plan": {
                "country": "in",
                "title_variants": ["Data Analyst", "BI Analyst", "SQL Analyst"],
                "location": "Bangalore",
                "target_postings": 100,
            },
        }
    )

    assert out["fetched_count"] == 2
    assert [p["id"] for p in out["postings"]] == ["round1-1", "round2-1"]


def test_plan_search_injects_seniority_and_work_mode_keywords(monkeypatch):
    """plan_search adds seniority and work_mode keywords into title_variants."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeStructuredPlanLLM(
            SearchPlan(
                country="us",
                title_variants=["Backend Engineer", "Software Engineer", "API Engineer"],
                location="Austin, Texas",
                work_mode="remote",
                seniority="Senior",
            )
        ),
    )

    out = graph_nodes.plan_search(
        {
            "role": "Backend Engineer",
            "location": "Austin, Texas",
            "seniority": "Senior",
            "work_mode": "remote",
            "retry_count": 0,
        }
    )

    plan = out["search_plan"]
    assert plan["country"] == "us"
    joined = " ".join(plan["title_variants"]).lower()
    assert "senior" in joined
    assert "remote" in joined
