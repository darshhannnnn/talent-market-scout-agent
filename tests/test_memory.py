"""Offline tests for LangGraph Store preference memory, persistence, CLI, salary, and Web API."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

import app.graph.nodes as graph_nodes
import app.main as app_main
import app.memory as app_memory
import app.services.skill_analysis as skill_analysis
import app.tools.jobs_api as jobs_api
import app.web.server as web_server
from app.config import CURRENCY_RATE_AS_OF, MIN_POSTINGS
from app.graph.workflow import build_graph
from app.schemas.clarity import ClarityAssessment, IntakeParse
from app.schemas.market_brief import BriefNarrative, MarketBrief
from app.schemas.search_plan import SearchPlan
from app.services.skill_analysis import SkillExtractionBatch


class _FakeRunnable:
    def __init__(self, handler):
        self._handler = handler

    def invoke(self, messages):
        return self._handler(messages)


class _FakeToolBoundRunnable:
    def invoke(self, messages):
        if any(getattr(m, "type", None) == "tool" for m in messages):
            return AIMessage(content="Done.", tool_calls=[])
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1},
                    "id": "fake-mem-call-1",
                    "type": "tool_call",
                }
            ],
        )


class _MemoryFakeLLM:
    def __init__(
        self,
        *,
        intake_fn=None,
        clarity_fn=None,
        plan_fn=None,
        fail_schemas: set | None = None,
    ):
        self._intake_fn = intake_fn or (
            lambda _m: IntakeParse(role="Data Analyst", location="Bangalore")
        )
        self._clarity_fn = clarity_fn or (
            lambda _m: ClarityAssessment(
                is_clear=True, role="Data Analyst", location="Bangalore", questions=[]
            )
        )
        self._plan_fn = plan_fn or (
            lambda _m: SearchPlan(
                country="in",
                title_variants=["Data Analyst", "BI Analyst", "SQL Analyst"],
                location="Bangalore",
            )
        )
        self._fail_schemas = fail_schemas or set()

    def with_structured_output(self, schema):
        if schema in self._fail_schemas:
            def _boom(_m):
                raise RuntimeError(f"forced failure for {schema.__name__}")

            return _FakeRunnable(_boom)
        if schema is IntakeParse:
            return _FakeRunnable(self._intake_fn)
        if schema is ClarityAssessment:
            return _FakeRunnable(self._clarity_fn)
        if schema is SearchPlan:
            return _FakeRunnable(self._plan_fn)
        if schema is SkillExtractionBatch:
            return _FakeRunnable(lambda _m: SkillExtractionBatch(items=[]))
        if schema is BriefNarrative:
            return _FakeRunnable(
                lambda _m: (_ for _ in ()).throw(RuntimeError("use template brief"))
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    def bind_tools(self, _tools):
        return _FakeToolBoundRunnable()


def _install_inr_postings_tool(monkeypatch, *, location: str = "Bangalore", count: int = MIN_POSTINGS):
    class _FakeSearchTool:
        name = "search_jobs"

        def invoke(self, args):
            postings = [
                {
                    "id": f"mem-{i}",
                    "title": f"{args.get('what', 'Data Analyst')} {i}",
                    "company": f"FinCorp {i}",
                    "location": args.get("where", location),
                    "salary_min": 800_000 + i * 25_000,
                    "salary_max": 1_200_000 + i * 25_000,
                    "salary_is_predicted": "0",
                    "created": "2026-12-10T00:00:00Z",
                    "description": "Python, SQL, and Tableau experience required.",
                    "redirect_url": f"https://example.com/job/{i}",
                    "raw": {"id": f"mem-{i}"},
                }
                for i in range(1, count + 1)
            ]
            return {
                "ok": True,
                "total_count": count,
                "returned_count": len(postings),
                "skipped_malformed": 0,
                "postings": postings,
            }

    monkeypatch.setattr(graph_nodes, "search_jobs", _FakeSearchTool())


@pytest.fixture(autouse=True)
def _offline_memory_env(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(jobs_api, "CACHE_DIR", tmp_path / "adzuna_cache")
    monkeypatch.delenv("HOSTED_DEMO", raising=False)
    monkeypatch.delenv("MEMORY_ENABLED", raising=False)
    web_server.reset_web_runtime()
    _install_inr_postings_tool(monkeypatch)


def test_explicit_currency_saved_then_applied_across_new_thread_and_snapshot_clean(monkeypatch):
    """(a)&(h) Explicit 'salary in USD' saves USD; new thread_id applies USD from memory; no PII/request leaks."""
    llm_run1 = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(
            role="Data Analyst",
            location="Bangalore",
            currency="USD",
            currency_explicit=True,
        ),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True,
            role="Data Analyst",
            location="Bangalore",
            currency="USD",
            currency_explicit=True,
            questions=[],
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm_run1)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm_run1)

    graph1 = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    res1 = graph1.invoke(
        {"request_raw": "Data Analyst, Bangalore, salary in USD"},
        config={"configurable": {"thread_id": "mem-run-1"}},
    )
    assert res1["currency"] == "USD"
    assert res1["currency_source"] == "user"
    assert any("save_preferences: saved currency=USD" in n for n in res1["run_notes"])

    # (h) Inspect InMemoryStore & JSON snapshot strictly for allowed namespace and keys only.
    store = app_memory.get_store()
    assert store.list_namespaces() == [("preferences", "local")]
    items = store.search(("preferences", "local"))
    assert {item.key for item in items} == {"currency"}
    assert store.get(("preferences", "local"), "currency").value == {"value": "USD"}

    snap = json.loads(app_memory.PREFERENCES_PATH.read_text(encoding="utf-8"))
    assert set(snap.keys()) == {"preferences"}
    assert set(snap["preferences"].keys()) == {"local"}
    assert set(snap["preferences"]["local"].keys()) == {"currency"}
    snap_dump = json.dumps(snap)
    for forbidden in ("Data Analyst", "Bangalore", "FinCorp", "salary in USD"):
        assert forbidden not in snap_dump

    # Run 2 in a brand-new thread_id with NO currency mentioned in request or LLM parse.
    llm_run2 = _MemoryFakeLLM()
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm_run2)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm_run2)

    graph2 = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    res2 = graph2.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "mem-run-2"}},
    )
    assert res2["currency"] == "USD"
    assert res2["currency_source"] == "memory"
    assert any("applied remembered preference: currency=USD" in n for n in res2["run_notes"])


def test_explicit_default_country_saved_and_applied(monkeypatch):
    """Explicit default country ('default country gb') saves and applies on subsequent runs."""
    llm1 = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(
            role="Data Analyst",
            location="Springfield",
            default_country="gb",
            country_explicit=True,
        ),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True,
            role="Data Analyst",
            location="Springfield",
            default_country="gb",
            country_explicit=True,
            questions=[],
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm1)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm1)

    graph1 = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    res1 = graph1.invoke(
        {"request_raw": "Data Analyst, Springfield, default country gb"},
        config={"configurable": {"thread_id": "mem-ctry-1"}},
    )
    assert res1["default_country"] == "gb"
    assert res1["country_source"] == "user"
    assert res1["search_plan"]["country"] == "gb"
    assert any("save_preferences: saved default_country=gb" in n for n in res1["run_notes"])

    llm2 = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(role="Data Analyst", location="Springfield"),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True, role="Data Analyst", location="Springfield", questions=[]
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm2)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm2)

    graph2 = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    res2 = graph2.invoke(
        {"request_raw": "Data Analyst, Springfield"},
        config={"configurable": {"thread_id": "mem-ctry-2"}},
    )
    assert res2["default_country"] == "gb"
    assert res2["country_source"] == "memory"
    assert res2["search_plan"]["country"] == "gb"
    assert any("applied remembered preference: default_country=gb" in n for n in res2["run_notes"])


def test_inferred_currency_and_country_never_saved(monkeypatch):
    """(b) Location-inferred currency (INR for Bangalore) has source 'inferred' and is never saved."""
    llm = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(
            role="Data Analyst",
            location="Bangalore",
            currency="INR",
            currency_explicit=False,
            default_country="in",
            country_explicit=False,
        ),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True,
            role="Data Analyst",
            location="Bangalore",
            currency="INR",
            currency_explicit=False,
            default_country="in",
            country_explicit=False,
            questions=[],
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    graph = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    res = graph.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "mem-inferred"}},
    )

    assert res["currency"] == "INR"
    assert res["currency_source"] == "inferred"
    assert res["country_source"] == "inferred"
    assert list(app_memory.get_store().search(("preferences", "local"))) == []
    assert not app_memory.PREFERENCES_PATH.exists()


def test_explicit_value_overrides_memory_and_updates_store(monkeypatch):
    """(c) Explicit currency in a later request overrides remembered USD and updates memory to GBP."""
    app_memory.save_preferences_to_store(
        app_memory.get_store(), currency="USD", default_country="us"
    )

    llm = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(
            role="Data Analyst",
            location="Bangalore",
            currency="GBP",
            currency_explicit=True,
        ),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True,
            role="Data Analyst",
            location="Bangalore",
            currency="GBP",
            currency_explicit=True,
            questions=[],
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    graph = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    res = graph.invoke(
        {"request_raw": "Data Analyst, Bangalore, salary in GBP"},
        config={"configurable": {"thread_id": "mem-override"}},
    )

    assert res["currency"] == "GBP"
    assert res["currency_source"] == "user"
    assert not any("applied remembered preference: currency=" in n for n in res["run_notes"])
    assert any("save_preferences: saved currency=GBP" in n for n in res["run_notes"])
    prefs = app_memory.load_preferences_from_store(app_memory.get_store())
    assert prefs["currency"] == "GBP"
    assert prefs["default_country"] == "us"


def test_persistence_across_simulated_process_restart(monkeypatch):
    """(d) A brand-new InMemoryStore hydrated from .memory/preferences.json restores saved preferences."""
    app_memory.save_preferences_to_store(
        app_memory.get_store(), currency="USD", default_country="gb"
    )
    assert app_memory.PREFERENCES_PATH.exists()

    # Simulate a new process: brand-new InMemoryStore created solely from the JSON snapshot.
    fresh_store, warnings = app_memory.create_store_from_snapshot(app_memory.PREFERENCES_PATH)
    assert isinstance(fresh_store, InMemoryStore)
    assert warnings == []
    assert app_memory.load_preferences_from_store(fresh_store) == {
        "currency": "USD",
        "default_country": "gb",
    }

    llm = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(role="Data Analyst", location="Springfield"),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True, role="Data Analyst", location="Springfield", questions=[]
        ),
        plan_fn=lambda _m: SearchPlan(
            country="in",
            title_variants=["Data Analyst", "BI Analyst", "SQL Analyst"],
            location="Springfield",
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    graph = build_graph(checkpointer=MemorySaver(), store=fresh_store)
    res = graph.invoke(
        {"request_raw": "Data Analyst, Springfield"},
        config={"configurable": {"thread_id": "mem-new-proc"}},
    )
    assert "__interrupt__" not in res
    assert res["currency"] == "USD"
    assert res["currency_source"] == "memory"
    assert res["default_country"] == "gb"
    assert res["country_source"] == "memory"
    assert res["search_plan"]["country"] == "gb"
    assert any("applied remembered preference: currency=USD" in n for n in res["run_notes"])
    assert any("applied remembered preference: default_country=gb" in n for n in res["run_notes"])


def test_corrupt_snapshot_does_not_crash_and_notes_warning(monkeypatch):
    """(e) Corrupt snapshot file starts empty without crashing and records a note."""
    app_memory.PREFERENCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    app_memory.PREFERENCES_PATH.write_text("{not valid json!!", encoding="utf-8")

    store, warnings = app_memory.reset_store(
        load_snapshot=True, snapshot_path=app_memory.PREFERENCES_PATH
    )
    assert warnings and "corrupt" in warnings[0].lower()
    assert app_memory.load_preferences_from_store(store) == {}

    llm = _MemoryFakeLLM()
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    graph = build_graph(checkpointer=MemorySaver(), store=store)
    res = graph.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "mem-corrupt"}},
    )
    assert res["final_report"]["rendered"] is True
    assert any("corrupt" in n.lower() for n in res["run_notes"])


def test_cli_no_memory_show_and_forget_flags(monkeypatch, capsys):
    """(f) --no-memory neither reads nor writes; --show-preferences prints only the 2 keys; --forget-preferences clears all."""
    app_memory.save_preferences_to_store(
        app_memory.get_store(), currency="USD", default_country="us"
    )

    # --show-preferences prints ONLY the two values.
    rc_show = app_main.main(["--show-preferences"])
    assert rc_show == 0
    show_out = [line.strip() for line in capsys.readouterr().out.strip().splitlines()]
    assert show_out == ["currency: USD", "default_country: us"]

    # --no-memory with explicit GBP skips reading USD AND skips writing GBP.
    llm = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(
            role="Data Analyst",
            location="Bangalore",
            currency="GBP",
            currency_explicit=True,
        ),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True,
            role="Data Analyst",
            location="Bangalore",
            currency="GBP",
            currency_explicit=True,
            questions=[],
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    rc_nomem_explicit = app_main.main(["Data Analyst, Bangalore, salary in GBP", "--no-memory"])
    assert rc_nomem_explicit == 0
    _ = capsys.readouterr()
    assert app_memory.load_preferences_from_store(app_memory.get_store()) == {
        "currency": "USD",
        "default_country": "us",
    }

    # --no-memory without currency also skips reading USD.
    llm_plain = _MemoryFakeLLM()
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm_plain)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm_plain)
    rc_nomem_plain = app_main.main(["Data Analyst, Bangalore", "--no-memory"])
    assert rc_nomem_plain == 0
    nomem_out = capsys.readouterr().out
    assert "currency=None" in nomem_out
    assert "applied remembered preference" not in nomem_out

    # --forget-preferences deletes store entries and snapshot file.
    assert app_memory.PREFERENCES_PATH.exists()
    rc_forget = app_main.main(["--forget-preferences"])
    assert rc_forget == 0
    _ = capsys.readouterr()
    assert app_memory.load_preferences_from_store(app_memory.get_store()) == {}
    assert list(app_memory.get_store().search(("preferences", "local"))) == []
    assert not app_memory.PREFERENCES_PATH.exists()


def test_hosted_mode_disables_memory_by_default_and_web_endpoints(monkeypatch):
    """(g) HOSTED_DEMO=true disables memory by default and /api/memory returns enabled=false."""
    app_memory.save_preferences_to_store(
        app_memory.get_store(), currency="USD", default_country="us"
    )
    monkeypatch.setenv("HOSTED_DEMO", "true")
    monkeypatch.setenv("LIVE_ACCESS_CODE", "secret-host-code")
    monkeypatch.delenv("MEMORY_ENABLED", raising=False)

    client = TestClient(web_server.app)
    resp_get = client.get("/api/memory")
    assert resp_get.status_code == 200
    assert resp_get.json() == {"enabled": False, "currency": None, "default_country": None}
    assert "secret-host-code" not in resp_get.text

    # DELETE in hosted mode reports enabled=false and does not expose or wipe local snapshot.
    resp_del = client.delete("/api/memory")
    assert resp_del.status_code == 200
    assert resp_del.json() == {
        "enabled": False,
        "cleared": False,
        "currency": None,
        "default_country": None,
    }
    assert app_memory.load_preferences_from_store(app_memory.get_store())["currency"] == "USD"

    # Running the graph under HOSTED_DEMO=true neither reads nor writes memory.
    llm = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(
            role="Data Analyst", location="Bangalore", currency="EUR", currency_explicit=True
        ),
        clarity_fn=lambda _m: ClarityAssessment(
            is_clear=True,
            role="Data Analyst",
            location="Bangalore",
            currency="EUR",
            currency_explicit=True,
            questions=[],
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    graph = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    graph.invoke(
        {"request_raw": "Data Analyst, Bangalore, salary in EUR"},
        config={"configurable": {"thread_id": "mem-hosted"}},
    )
    assert app_memory.load_preferences_from_store(app_memory.get_store())["currency"] == "USD"


def test_hitl_clarify_and_approve_plan_work_together_with_memory(monkeypatch):
    """(i) Clarification and plan-approval interrupts still resume cleanly on one thread_id with memory enabled."""
    responses = iter(
        [
            ClarityAssessment(
                is_clear=False,
                role="Engineer",
                location="Texas",
                questions=["Which discipline and currency?"],
            ),
            ClarityAssessment(
                is_clear=True,
                role="Software Engineer",
                location="Austin",
                currency="EUR",
                currency_explicit=True,
                questions=[],
            ),
        ]
    )
    llm = _MemoryFakeLLM(
        intake_fn=lambda _m: IntakeParse(role="Engineer", location="Texas"),
        clarity_fn=lambda _m: next(responses),
        plan_fn=lambda _m: SearchPlan(
            country="us",
            title_variants=["Software Engineer", "Backend Engineer", "Full Stack Developer"],
            location="Austin, Texas",
        ),
    )
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    graph = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    cfg = {"configurable": {"thread_id": "mem-hitl-both"}}

    pause1 = graph.invoke(
        {"request_raw": "Engineer, Texas", "approve_plan": True},
        config=cfg,
    )
    assert pause1["__interrupt__"][0].value["kind"] == "clarification"

    pause2 = graph.invoke(
        Command(resume=["Software Engineer in Austin, salary in EUR"]),
        config=cfg,
    )
    assert pause2["__interrupt__"][0].value["kind"] == "plan_approval"
    # Clarify answer naming EUR should already be saved before plan_search/approve_plan!
    assert app_memory.load_preferences_from_store(app_memory.get_store())["currency"] == "EUR"

    final = graph.invoke(Command(resume={"action": "approve"}), config=cfg)
    assert "__interrupt__" not in final
    assert final["currency"] == "EUR"
    assert final["currency_source"] == "user"
    assert final["final_report"]["rendered"] is True


def test_salary_reports_in_remembered_currency_with_rate_and_unknown_fallback(monkeypatch):
    """(j) Remembered USD converts Bangalore INR pay with CURRENCY_RATE_AS_OF; unknown XYZ falls back cleanly."""
    app_memory.save_preferences_to_store(app_memory.get_store(), currency="USD")
    llm = _MemoryFakeLLM()
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    graph = build_graph(checkpointer=MemorySaver(), store=app_memory.get_store())
    res_usd = graph.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "mem-sal-usd"}},
    )
    comp = res_usd["analysis"]["compensation"]
    assert comp["currency"] == "USD"
    assert any(
        "INR->USD" in a and CURRENCY_RATE_AS_OF in a for a in comp["assumptions"]
    )
    brief = MarketBrief.model_validate(res_usd["final_report"])
    assert brief.recommendations.salary_band.currency == "USD"
    assert any(
        "INR->USD" in a and CURRENCY_RATE_AS_OF in a for a in brief.run_notes.assumptions
    )

    # Unknown remembered currency XYZ falls back to local INR with clear assumption note.
    app_memory.save_preferences_to_store(app_memory.get_store(), currency="XYZ")
    res_xyz = graph.invoke(
        {"request_raw": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "mem-sal-xyz"}},
    )
    comp_xyz = res_xyz["analysis"]["compensation"]
    assert comp_xyz["currency"] == "INR"
    assert any("No exchange rate configured for XYZ" in a for a in comp_xyz["assumptions"])


def test_local_web_memory_endpoints_and_ui_chip_contract(monkeypatch):
    """(k) GET/DELETE /api/memory work locally with zero secrets, and static UI preserves 10 steps + chip."""
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyMemorySecretTestKey987")
    monkeypatch.setenv("ADZUNA_APP_KEY", "secret-adzuna-key-123")
    monkeypatch.setenv("ADZUNA_APP_ID", "secret-adzuna-id-456")

    app_memory.save_preferences_to_store(
        app_memory.get_store(), currency="USD", default_country="us"
    )
    client = TestClient(web_server.app)

    g = client.get("/api/memory")
    assert g.status_code == 200
    assert g.json() == {"enabled": True, "currency": "USD", "default_country": "us"}
    for secret in ("AIzaSy", "secret-adzuna-key-123", "secret-adzuna-id-456"):
        assert secret not in g.text

    d = client.delete("/api/memory")
    assert d.status_code == 200
    assert d.json() == {
        "enabled": True,
        "cleared": True,
        "currency": None,
        "default_country": None,
    }
    assert not app_memory.PREFERENCES_PATH.exists()

    g2 = client.get("/api/memory")
    assert g2.json() == {"enabled": True, "currency": None, "default_country": None}

    # Verify SSE run emits applied remembered preference and UI folds load/save into 10 steps.
    app_memory.save_preferences_to_store(app_memory.get_store(), currency="USD")
    llm = _MemoryFakeLLM()
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: llm)

    start_resp = client.post("/api/runs/start", json={"request": "Data Analyst, Bangalore"})
    assert start_resp.status_code == 200
    assert "applied remembered preference: currency=USD" in start_resp.text

    # UI contract check: still 10 steps, chip & Forget button present, memory tag supported.
    index_html = (web_server.STATIC_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (web_server.STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert 'id="memory-pref-chip"' in index_html
    assert "Remembered preferences:" in index_html
    assert 'id="forget-memory-btn"' in index_html
    assert "Forget" in index_html
    assert "Step 1 of 10" in index_html
    assert len(re.findall(r"\bnum:\s*\d+", app_js)) == 10
    assert 'nodeName === "load_preferences"' in app_js
    assert 'nodeName === "save_preferences"' in app_js
    assert "/api/memory" in app_js
