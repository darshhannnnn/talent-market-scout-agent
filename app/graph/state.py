"""Typed state definition for the Talent Market Scout graph."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    """Shared graph state flowing across Talent Market Scout nodes."""

    request_raw: str  # Original raw user query string
    role: str | None  # Parsed target job role title
    location: str | None  # Parsed target city, region, or country
    seniority: str | None  # Target seniority level if specified
    work_mode: str | None  # Preferred work arrangement (remote, hybrid, onsite)
    currency: str | None  # Target currency code for salary reporting
    currency_source: str | None  # Provenance of currency: 'user' | 'memory' | 'inferred' | None
    default_country: str | None  # Explicit or remembered Adzuna country code
    country_source: str | None  # Provenance of default_country: 'user' | 'memory' | 'inferred' | None
    memory_enabled: bool  # Whether Store preference loading/saving is active for this run
    user_id: str  # User identifier for Store preference namespace (defaults to 'local')
    clarification_questions: list[str]  # Pending follow-up questions when request is ambiguous
    asked_questions: list[str]  # All clarification questions asked across clarify rounds
    clarification_answers: list[str]  # User responses to clarification questions
    clarification_round: int  # Number of clarification rounds completed (max 2)
    approve_plan: bool  # Pause after plan_search for user approval or edit when True
    search_plan: dict  # Structured search parameters and broadening metadata
    postings: list[dict]  # Raw or cleaned job posting records
    fetched_count: int  # Total postings returned by fetch_postings
    unique_count: int  # Postings remaining after deduplication
    relevant_count: int  # Postings matching relevance filters after cleaning
    retry_count: int  # Number of search-broadening retries attempted
    data_limited: bool  # True when relevant postings stay below MIN_POSTINGS after retries
    dataset_notes: list[str]  # Caveats about dataset size or coverage limitations
    analysis: dict  # Aggregated salary, skill, and market metrics
    batch_skill_results: Annotated[list[dict], operator.add]  # Parallel extract_batch outputs merged by analyse
    final_report: dict  # Formatted output brief and rendered artifacts
    run_notes: Annotated[list[str], operator.add]  # Append-only execution trace notes
