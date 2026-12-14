"""Conditional routing functions for the Talent Market Scout graph."""

from __future__ import annotations

from typing import Literal

from langgraph.types import Send

import app.config as app_config
import app.services.skill_analysis as skill_analysis_mod
from app.config import BATCH_SIZE, MIN_POSTINGS
from app.graph.state import ScoutState


def route_after_assess(state: ScoutState) -> Literal["clarify", "save_preferences"]:
    """Route to clarify when clarification questions exist, otherwise save_preferences."""
    if state.get("clarification_questions"):
        return "clarify"
    return "save_preferences"


def route_after_clarify(state: ScoutState) -> Literal["clarify", "save_preferences"]:
    """Allow at most 2 clarification rounds before proceeding to save_preferences."""
    if state.get("clarification_questions") and state.get("clarification_round", 0) < 2:
        return "clarify"
    return "save_preferences"


def route_after_plan(state: ScoutState) -> Literal["approve_plan", "fetch_postings"]:
    """Route to approve_plan when plan review is enabled, otherwise fetch_postings."""
    if state.get("approve_plan"):
        return "approve_plan"
    return "fetch_postings"


def _effective_batch_size() -> int:
    """Resolve active BATCH_SIZE, honoring patches to edges, config, or skill_analysis."""
    default_bs = 200
    for candidate in (BATCH_SIZE, app_config.BATCH_SIZE, skill_analysis_mod.BATCH_SIZE):
        if int(candidate) != default_bs:
            return max(1, int(candidate))
    return max(1, int(BATCH_SIZE))


def route_after_clean(state: ScoutState) -> Literal["broaden_search", "analyse"] | list[Send]:
    """Broaden search up to 2 retries below MIN_POSTINGS; fan out >BATCH_SIZE via Send, else analyse."""
    relevant = state.get("relevant_count", 0)
    retries = state.get("retry_count", 0)
    if relevant < MIN_POSTINGS and retries < 2:
        return "broaden_search"

    postings = list(state.get("postings") or [])
    eff_batch_size = _effective_batch_size()
    if len(postings) > eff_batch_size:
        return [
            Send(
                "extract_batch",
                {
                    "batch_index": idx,
                    "batch_postings": postings[start : start + eff_batch_size],
                },
            )
            for idx, start in enumerate(range(0, len(postings), eff_batch_size))
        ]
    return "analyse"
