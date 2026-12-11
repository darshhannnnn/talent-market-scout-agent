"""Offline unit tests for skill aliases, per-posting deduplication, and 200-item batching."""

from __future__ import annotations

import json

import app.services.skill_analysis as skill_analysis
from app.services.skill_aliases import normalize_skill
from app.services.skill_analysis import PostingSkills, SkillExtractionBatch, analyze_skills


def test_skill_alias_merging_and_once_per_posting(monkeypatch):
    class _FakeStructured:
        def invoke(self, _messages):
            return SkillExtractionBatch(
                items=[
                    # Mentions Postgres and PostgreSQL in same posting -> counted ONCE as PostgreSQL.
                    PostingSkills(posting_id="1", skills=["Postgres", "PostgreSQL", "py", "JS"]),
                    # Mentions postgres sql and ms excel -> PostgreSQL and Excel.
                    PostingSkills(posting_id="2", skills=["postgres sql", "ms excel", "powerbi"]),
                    # Mentions Python3 and ML -> Python and Machine Learning.
                    PostingSkills(posting_id="3", skills=["python3", "ML", "Python"]),
                ]
            )

    class _FakeLLM:
        def with_structured_output(self, schema):
            assert schema is SkillExtractionBatch
            return _FakeStructured()

    monkeypatch.setattr(skill_analysis, "get_llm", lambda: _FakeLLM())

    assert normalize_skill("Postgres") == "PostgreSQL"
    assert normalize_skill("postgres sql") == "PostgreSQL"
    assert normalize_skill("ms excel") == "Excel"
    assert normalize_skill("powerbi") == "Power BI"
    assert normalize_skill("data analytics") == "Data Analytics"
    assert normalize_skill("Data Analytics") == "Data Analytics"

    postings = [
        {"id": "1", "title": "Data Analyst", "description": "Postgres and Python"},
        {"id": "2", "title": "BI Analyst", "description": "Excel and Power BI"},
        {"id": "3", "title": "ML Analyst", "description": "Python3 and ML"},
    ]
    res = analyze_skills(postings)

    assert res["batches"] == 1
    assert res["total_analysed"] == 3
    by_skill = res["by_skill"]
    assert by_skill["PostgreSQL"] == {"count": 2, "pct": 66.67, "posting_ids": ["1", "2"]}
    assert by_skill["Python"] == {"count": 2, "pct": 66.67, "posting_ids": ["1", "3"]}
    # Sorted descending by count, then alphabetically.
    counts = [item["count"] for item in res["skills"]]
    assert counts == sorted(counts, reverse=True)


def test_skill_batching_450_postings_3_batches_no_double_count(monkeypatch):
    """450 postings split into 3 batches (<=200); overlapping IDs are never double counted."""
    batch_sizes: list[int] = []

    class _FakeBatchStructured:
        def invoke(self, messages):
            items_in = json.loads(messages[-1].content)
            batch_sizes.append(len(items_in))
            return SkillExtractionBatch(
                items=[
                    PostingSkills(posting_id=row["posting_id"], skills=["Python", "SQL"])
                    for row in items_in
                ]
            )

    class _FakeLLM:
        def with_structured_output(self, _schema):
            return _FakeBatchStructured()

    monkeypatch.setattr(skill_analysis, "get_llm", lambda: _FakeLLM())

    # 440 unique IDs + 10 overlapping IDs across batch boundaries = 450 list items -> 3 batches.
    postings = [
        {"id": f"p-{i}", "title": "Data Analyst", "description": "Python SQL"}
        for i in range(440)
    ] + [
        {"id": f"p-{i}", "title": "Data Analyst", "description": "Python SQL"}
        for i in range(10)
    ]

    res = analyze_skills(postings)

    assert batch_sizes == [200, 200, 50]
    assert res["batches"] == 3
    assert res["total_analysed"] == 440
    assert res["by_skill"]["Python"]["count"] == 440
    assert res["by_skill"]["SQL"]["count"] == 440
    assert len(res["by_skill"]["Python"]["posting_ids"]) == 440


def test_skill_extraction_retries_once_then_falls_back_to_keywords(monkeypatch):
    """LLM failure retries once per batch then uses deterministic keyword matching."""
    attempts = {"n": 0}

    class _FailingStructured:
        def invoke(self, _messages):
            attempts["n"] += 1
            raise RuntimeError("simulated malformed structured output")

    class _FakeLLM:
        def with_structured_output(self, _schema):
            return _FailingStructured()

    monkeypatch.setattr(skill_analysis, "get_llm", lambda: _FakeLLM())

    postings = [
        {"id": "k1", "title": "Data Analyst", "description": "Must know Python, PostgreSQL, and Power BI."},
        {"id": "k2", "title": "BI Developer", "description": "Strong SQL and MS Excel skills required."},
    ]
    res = analyze_skills(postings)

    assert attempts["n"] == 2  # 1 initial + 1 retry
    assert res["batches"] == 1
    assert any("keyword fallback" in note.lower() for note in res["notes"])
    assert res["by_skill"]["Python"]["count"] == 1
    assert res["by_skill"]["PostgreSQL"]["count"] == 1
    assert res["by_skill"]["Power BI"]["count"] == 1
    assert res["by_skill"]["SQL"]["count"] == 1
    assert res["by_skill"]["Excel"]["count"] == 1
