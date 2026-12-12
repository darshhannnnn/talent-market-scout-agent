"""Offline tests for plan_search and LLM tool-calling fetch_postings."""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

import app.graph.nodes as graph_nodes
from app.schemas.search_plan import SearchPlan


class _FakeToolCallingLLM:
    """Fake LLM implementing bind_tools() and scripted or callable AIMessage responses."""

    def __init__(self, responses):
        self._responses = list(responses) if isinstance(responses, list) else responses
        self.seen_messages: list[list] = []

    def bind_tools(self, tools):
        assert any(getattr(t, "name", None) == "search_jobs" for t in tools)
        return self

    def invoke(self, messages):
        round_idx = len(self.seen_messages)
        self.seen_messages.append(list(messages))
        if callable(self._responses):
            return self._responses(round_idx, messages)
        return self._responses.pop(0)


class _FakeStructuredPlanLLM:
    def __init__(self, plan: SearchPlan):
        self._plan = plan

    def with_structured_output(self, schema):
        assert schema is SearchPlan
        return self

    def invoke(self, _messages):
        return self._plan


def test_fetch_postings_first_variant_only_triggers_coverage_topup(monkeypatch):
    """5(a) Fake LLM requesting only the first variant still queries all variants via top-up."""
    fake_llm = _FakeToolCallingLLM(
        [
            AIMessage(
                content="Searching first variant.",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": "Data Analyst",
                            "where": "Bangalore",
                            "country": "in",
                            "page": 1,
                            "results_per_page": 25,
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
                "total_count": 50,
                "returned_count": 1,
                "skipped_malformed": 0,
                "postings": [{"id": f"id-{len(tool_calls_seen)}", "title": args["what"]}],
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
                "target_postings": 90,
            },
        }
    )

    assert [c["what"] for c in tool_calls_seen] == ["Data Analyst", "BI Analyst", "SQL Analyst"]
    assert out["fetched_count"] == 3
    assert [p["id"] for p in out["postings"]] == ["id-1", "id-2", "id-3"]
    assert any("coverage top-up" in note.lower() for note in out["run_notes"])
    assert any(isinstance(m, ToolMessage) for m in fake_llm.seen_messages[1])


def test_fetch_postings_all_variants_covered_skips_topup(monkeypatch):
    """5(b) Fake LLM that covers all variants triggers no coverage top-up."""
    variants = ["Data Analyst", "BI Analyst", "SQL Analyst"]
    fake_llm = _FakeToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": v, "where": "Bangalore", "country": "in", "page": 1},
                        "id": f"tc-{i}",
                        "type": "tool_call",
                    }
                    for i, v in enumerate(variants, start=1)
                ],
            ),
            AIMessage(content="All covered.", tool_calls=[]),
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
                "total_count": 10,
                "returned_count": 1,
                "skipped_malformed": 0,
                "postings": [{"id": f"cov-{len(tool_calls_seen)}", "title": args["what"]}],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())

    out = graph_nodes.fetch_postings(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "search_plan": {
                "country": "in",
                "title_variants": variants,
                "location": "Bangalore",
                "target_postings": 90,
            },
        }
    )

    assert [c["what"] for c in tool_calls_seen] == variants
    assert not any("coverage top-up" in note.lower() for note in out["run_notes"])
    assert len([n for n in out["run_notes"] if "variant stats:" in n]) == 3


def test_fetch_postings_respects_per_variant_budget_split(monkeypatch):
    """5(c) Per-variant budget splits target_postings on pass 1 and caps deeper pages."""
    variants = ["Data Analyst", "Junior Data Analyst", "Senior Data Analyst", "BI Analyst"]
    fake_llm = _FakeToolCallingLLM(
        [
            # Pass 1: LLM asks for results_per_page=50, code enforces per_variant_budget=25 (100 // 4).
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": v,
                            "where": "Bangalore",
                            "country": "in",
                            "page": 1,
                            "results_per_page": 50,
                        },
                        "id": f"p1-{i}",
                        "type": "tool_call",
                    }
                    for i, v in enumerate(variants, start=1)
                ],
            ),
            # Pass 2: Remaining budget is 35; LLM requests 50 -> page 2 uses constant page size 25.
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": "Data Analyst",
                            "where": "Bangalore",
                            "country": "in",
                            "page": 2,
                            "results_per_page": 50,
                        },
                        "id": "p2-1",
                        "type": "tool_call",
                    }
                ],
            ),
            # Pass 3: Fetch page 3 at the same constant page size 25 to cover remaining budget.
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": "Data Analyst",
                            "where": "Bangalore",
                            "country": "in",
                            "page": 3,
                            "results_per_page": 10,
                        },
                        "id": "p3-1",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)

    yields = {
        ("Data Analyst", 1): 25,
        ("Junior Data Analyst", 1): 10,
        ("Senior Data Analyst", 1): 25,
        ("BI Analyst", 1): 5,
        ("Data Analyst", 2): 25,
        ("Data Analyst", 3): 25,
    }
    recorded_rpps: list[tuple[str, int, int]] = []

    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            key = (args["what"], args["page"])
            recorded_rpps.append((args["what"], args["page"], args["results_per_page"]))
            count = min(args["results_per_page"], yields[key])
            return {
                "ok": True,
                "total_count": 200,
                "returned_count": count,
                "skipped_malformed": 0,
                "postings": [{"id": f"{args['what']}-{args['page']}-{j}"} for j in range(count)],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())

    out = graph_nodes.fetch_postings(
        {
            "search_plan": {
                "country": "in",
                "title_variants": variants,
                "location": "Bangalore",
                "target_postings": 100,
            }
        }
    )

    assert recorded_rpps[:4] == [
        ("Data Analyst", 1, 25),
        ("Junior Data Analyst", 1, 25),
        ("Senior Data Analyst", 1, 25),
        ("BI Analyst", 1, 25),
    ]
    assert recorded_rpps[4] == ("Data Analyst", 2, 25)
    assert recorded_rpps[5] == ("Data Analyst", 3, 25)
    assert out["fetched_count"] == 115


def test_constant_results_per_page_and_consecutive_pages_mocked_http(monkeypatch, tmp_path):
    """Every HTTP request for a variant uses constant results_per_page and consecutive pages without gaps."""
    import app.tools.jobs_api as jobs_api
    from app.config import AdzunaSettings

    monkeypatch.setattr(jobs_api, "CACHE_DIR", tmp_path / "adzuna_cache")
    monkeypatch.setenv("ADZUNA_CACHE", "false")

    monkeypatch.setattr(
        jobs_api,
        "load_adzuna_settings",
        lambda: AdzunaSettings(
            adzuna_app_id="test-id",
            adzuna_app_key="test-key",
            adzuna_default_country="in",
        ),
    )

    variants = ["Data Analyst", "BI Analyst", "SQL Analyst"]  # target=75 -> per_variant_budget=25
    fake_llm = _FakeToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": v, "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 50},
                        "id": f"c1-{i}",
                        "type": "tool_call",
                    }
                    for i, v in enumerate(variants, start=1)
                ],
            ),
            # LLM tries a larger page size and skips page 2 -> code keeps size=25 and page=2, then 3.
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 4, "results_per_page": 50},
                        "id": "c2-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 3, "results_per_page": 10},
                        "id": "c3-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Done.", tool_calls=[]),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)

    http_requests: list[tuple[str, str, int]] = []

    class _FakeHTTPResponse:
        status_code = 200

        def __init__(self, what: str, page: int, rpp: int):
            self._what = what
            self._page = page
            self._rpp = rpp

        def json(self):
            count = 10 if self._what != "Data Analyst" else self._rpp
            return {
                "count": 100,
                "results": [
                    {"id": f"{self._what}-p{self._page}-{idx}", "title": self._what}
                    for idx in range(count)
                ],
            }

    def _fake_http_get(url, params=None, timeout=None):
        page_num = int(url.rstrip("/").split("/")[-1])
        what = params["what"]
        rpp = int(params["results_per_page"])
        http_requests.append((what, page_num, rpp))
        return _FakeHTTPResponse(what, page_num, rpp)

    monkeypatch.setattr(jobs_api.httpx, "get", _fake_http_get)

    graph_nodes.fetch_postings(
        {
            "search_plan": {
                "country": "in",
                "title_variants": variants,
                "location": "Bangalore",
                "target_postings": 75,
            }
        }
    )

    da_requests = [(page, rpp) for what, page, rpp in http_requests if what == "Data Analyst"]
    assert [page for page, _ in da_requests] == [1, 2, 3]
    assert len({rpp for _, rpp in da_requests}) == 1
    assert da_requests[0][1] == 25


def test_fetch_postings_bounded_by_max_tool_rounds(monkeypatch):
    """5(d) MAX_TOOL_ROUNDS bounds the LLM loop even if it keeps emitting tool calls."""
    variants = ["Data Analyst", "BI Analyst", "SQL Analyst"]

    def _endless_llm(round_idx, _messages):
        if round_idx == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": v, "where": "Bangalore", "country": "in", "page": 1},
                        "id": f"r0-{i}",
                        "type": "tool_call",
                    }
                    for i, v in enumerate(variants, start=1)
                ],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": round_idx + 1},
                    "id": f"r{round_idx}-1",
                    "type": "tool_call",
                }
            ],
        )

    fake_llm = _FakeToolCallingLLM(_endless_llm)
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)

    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            return {
                "ok": True,
                "total_count": 500,
                "returned_count": 1,
                "skipped_malformed": 0,
                "postings": [{"id": f"{args['what']}-p{args['page']}"}],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())

    out = graph_nodes.fetch_postings(
        {
            "search_plan": {
                "country": "in",
                "title_variants": variants,
                "location": "Bangalore",
                "target_postings": 100,
            }
        }
    )

    assert len(fake_llm.seen_messages) == graph_nodes.MAX_TOOL_ROUNDS
    # Round 0 calls 3 variants + rounds 1..5 call 1 each = 8 postings.
    assert out["fetched_count"] == 8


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
    variants = ["Data Analyst", "BI Analyst", "SQL Analyst"]
    fake_llm = _FakeToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": v, "where": "Bangalore", "country": "in", "page": 1},
                        "id": f"tc-{i}",
                        "type": "tool_call",
                    }
                    for i, v in enumerate(variants, start=1)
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
                "postings": [{"id": f"round2-{args['what']}", "title": args["what"]}],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())

    out = graph_nodes.fetch_postings(
        {
            "postings": [{"id": "round1-1", "title": "BI Analyst"}],
            "search_plan": {
                "country": "in",
                "title_variants": variants,
                "location": "Bangalore",
                "target_postings": 100,
            },
        }
    )

    assert out["fetched_count"] == 4
    assert out["postings"][0]["id"] == "round1-1"
    assert [p["id"] for p in out["postings"][1:]] == [
        "round2-Data Analyst",
        "round2-BI Analyst",
        "round2-SQL Analyst",
    ]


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


def test_plan_search_drops_excluded_discipline_variants_and_records_run_note(monkeypatch):
    """plan_search drops 'Systems Engineer', logs it in run_notes, and pads to 3 clean variants."""
    monkeypatch.setattr(
        graph_nodes,
        "get_llm",
        lambda: _FakeStructuredPlanLLM(
            SearchPlan(
                country="us",
                title_variants=["Software Engineer", "Systems Engineer", "Full Stack Developer"],
                location="Austin, Texas",
            )
        ),
    )

    out = graph_nodes.plan_search(
        {
            "role": "Software Engineer",
            "location": "Austin, Texas",
            "retry_count": 0,
        }
    )

    variants = out["search_plan"]["title_variants"]
    assert "Systems Engineer" not in variants
    assert variants[:2] == ["Software Engineer", "Full Stack Developer"]
    assert len(variants) >= 3
    assert any(
        "dropped" in n.lower() and "systems engineer" in n.lower()
        for n in out["run_notes"]
    )


def test_fixed_results_per_page_25_enforced_regardless_of_llm_or_variant_count(monkeypatch):
    """results_per_page is fixed at 25 for every variant/page, ignoring LLM overrides and variant count."""
    variants = ["Software Engineer", "Backend Engineer"]  # target=100 -> would be 50 if split by 2
    fake_llm = _FakeToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": "Software Engineer",
                            "where": "Austin, Texas",
                            "country": "us",
                            "page": 1,
                            "results_per_page": 50,
                        },
                        "id": "fx-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": "Backend Engineer",
                            "where": "Austin, Texas",
                            "country": "us",
                            "page": 1,
                            "results_per_page": 5,
                        },
                        "id": "fx-2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "what": "Software Engineer",
                            "where": "Austin, Texas",
                            "country": "us",
                            "page": 2,
                            "results_per_page": 10,
                        },
                        "id": "fx-3",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Done.", tool_calls=[]),
        ]
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: fake_llm)

    seen_calls: list[tuple[str, int, int]] = []

    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            seen_calls.append((args["what"], args["page"], args["results_per_page"]))
            return {
                "ok": True,
                "total_count": 100,
                "returned_count": 25,
                "skipped_malformed": 0,
                "postings": [{"id": f"{args['what']}-{args['page']}-{i}"} for i in range(25)],
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())

    graph_nodes.fetch_postings(
        {
            "role": "Software Engineer",
            "location": "Austin, Texas",
            "search_plan": {
                "country": "us",
                "title_variants": variants,
                "location": "Austin, Texas",
                "target_postings": 100,
            },
        }
    )

    assert seen_calls == [
        ("Software Engineer", 1, 25),
        ("Backend Engineer", 1, 25),
        ("Software Engineer", 2, 25),
    ]
