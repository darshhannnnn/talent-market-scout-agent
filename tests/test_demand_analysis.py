"""Unit tests for demand analysis, clean_dedupe rejected samples, and analyse node."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import app.graph.nodes as graph_nodes
from app.services.demand_analysis import analyze_demand, normalize_employer_name


def test_employer_name_normalization_merges_legal_suffixes():
    assert normalize_employer_name("Acme Inc") == "acme"
    assert normalize_employer_name("ACME") == "acme"
    assert normalize_employer_name("Acme, LLC.") == "acme"
    assert normalize_employer_name("Acme Pvt Ltd") == "acme"


def test_demand_analysis_recency_buckets_employers_and_missing_fields():
    ref = datetime(2026, 12, 12, 0, 0, tzinfo=timezone.utc)
    postings = [
        {"id": "p1", "company": "Acme Inc", "created": (ref - timedelta(days=2)).isoformat()},
        {"id": "p2", "company": "ACME", "created": (ref - timedelta(days=10)).isoformat()},
        {"id": "p3", "company": "Beta Corp", "created": (ref - timedelta(days=20)).isoformat()},
        {"id": "p4", "company": None, "created": (ref - timedelta(days=40)).isoformat()},
        {"id": "p5", "company": "Gamma Ltd", "created": None},
    ]

    result = analyze_demand(postings, reference_date=ref)

    assert result["relevant_count"] == 5
    rec = result["recency"]
    assert rec["within_7_days"] == 1
    assert rec["within_7_days_ids"] == ["p1"]
    assert rec["within_14_days"] == 2
    assert rec["within_14_days_ids"] == ["p1", "p2"]
    assert rec["within_30_days"] == 3
    assert rec["within_30_days_ids"] == ["p1", "p2", "p3"]
    assert rec["median_age_days"] == 15.0  # median of [2, 10, 20, 40]
    assert rec["missing_date_count"] == 1
    assert rec["missing_date_posting_ids"] == ["p5"]

    assert result["missing_company_count"] == 1
    assert result["missing_company_posting_ids"] == ["p4"]
    top = result["top_employers"]
    assert top[0]["normalized_key"] == "acme"
    assert top[0]["count"] == 2
    assert top[0]["posting_ids"] == ["p1", "p2"]


def test_analyse_node_zero_postings_ends_gracefully():
    out = graph_nodes.analyse(
        {
            "postings": [],
            "location": "Pune",
            "search_plan": {"country": "in"},
            "data_limited": True,
            "dataset_notes": ["No relevant postings found after 2 broadening attempts."],
        }
    )

    analysis = out["analysis"]
    assert analysis["batches"] == 0
    assert analysis["data_limited"] is True
    assert analysis["demand"]["relevant_count"] == 0
    assert analysis["compensation"]["n_disclosed"] == 0
    assert analysis["compensation"]["insufficient_data"] is True
    assert analysis["skills"]["skills"] == []


def test_clean_dedupe_records_sample_rejected_titles_in_run_notes():
    out = graph_nodes.clean_dedupe(
        {
            "role": "Data Analyst",
            "retry_count": 0,
            "search_plan": {"title_variants": ["Data Analyst", "BI Analyst"]},
            "postings": [
                {"id": "1", "title": "Data Analyst", "company": "Alpha", "location": "Pune"},
                {"id": "2", "title": "HR Executive", "company": "Beta", "location": "Pune"},
                {"id": "3", "title": None, "company": "Gamma", "location": "Pune"},
            ],
        }
    )

    assert out["relevant_count"] == 1
    rejected_notes = [n for n in out["run_notes"] if "rejected samples" in n]
    assert len(rejected_notes) == 1
    assert "HR Executive" in rejected_notes[0]
    assert "[missing title]" in rejected_notes[0]
