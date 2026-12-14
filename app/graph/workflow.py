"""LangGraph workflow builder for Talent Market Scout."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer

from app.graph.edges import (
    route_after_assess,
    route_after_clarify,
    route_after_clean,
    route_after_plan,
)
from app.graph.nodes import (
    analyse,
    approve_plan,
    assess_clarity,
    broaden_search,
    clarify,
    clean_dedupe,
    extract_batch,
    fetch_postings,
    intake,
    load_preferences,
    plan_search,
    render_outputs,
    save_preferences,
    write_brief,
)
from app.graph.state import ScoutState
from app.memory import get_store


def build_graph(checkpointer: Checkpointer = None, *, store: BaseStore | None = None):
    """Build and compile the Talent Market Scout StateGraph."""
    graph = StateGraph(ScoutState)

    graph.add_node("intake", intake)
    graph.add_node("load_preferences", load_preferences)
    graph.add_node("assess_clarity", assess_clarity)
    graph.add_node("clarify", clarify)
    graph.add_node("save_preferences", save_preferences)
    graph.add_node("plan_search", plan_search)
    graph.add_node("approve_plan", approve_plan)
    graph.add_node("fetch_postings", fetch_postings)
    graph.add_node("clean_dedupe", clean_dedupe)
    graph.add_node("broaden_search", broaden_search)
    graph.add_node("extract_batch", extract_batch)
    graph.add_node("analyse", analyse)
    graph.add_node("write_brief", write_brief)
    graph.add_node("render_outputs", render_outputs)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "load_preferences")
    graph.add_edge("load_preferences", "assess_clarity")
    graph.add_conditional_edges(
        "assess_clarity",
        route_after_assess,
        {"clarify": "clarify", "save_preferences": "save_preferences"},
    )
    graph.add_conditional_edges(
        "clarify",
        route_after_clarify,
        {"clarify": "clarify", "save_preferences": "save_preferences"},
    )
    graph.add_edge("save_preferences", "plan_search")
    graph.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"},
    )
    graph.add_edge("approve_plan", "fetch_postings")
    graph.add_edge("fetch_postings", "clean_dedupe")
    graph.add_conditional_edges(
        "clean_dedupe",
        route_after_clean,
        {
            "broaden_search": "broaden_search",
            "extract_batch": "extract_batch",
            "analyse": "analyse",
        },
    )
    graph.add_edge("extract_batch", "analyse")
    graph.add_edge("broaden_search", "fetch_postings")
    graph.add_edge("analyse", "write_brief")
    graph.add_edge("write_brief", "render_outputs")
    graph.add_edge("render_outputs", END)

    resolved_store = store if store is not None else get_store()
    return graph.compile(checkpointer=checkpointer, store=resolved_store)
