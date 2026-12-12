"""Offline unit tests for skill aliases, generic filtering, hybrid union, and 200-item batching."""

from __future__ import annotations

import json

import app.services.skill_analysis as skill_analysis
from app.services.skill_aliases import extract_skills_keywords, is_generic_skill, normalize_skill
from app.services.skill_analysis import PostingSkills, SkillExtractionBatch, analyze_skills


def test_skill_alias_merging_and_once_per_posting(monkeypatch):
    class _FakeStructured:
        def invoke(self, _messages):
            return SkillExtractionBatch(
                items=[
                    # Mentions Postgres and PostgreSQL in same posting -> counted ONCE as PostgreSQL.
                    PostingSkills(posting_id="1", skills=["Postgres", "PostgreSQL", "py", "JS"]),
                    # Mentions postgres sql, ms excel, powerbi.
                    PostingSkills(posting_id="2", skills=["postgres sql", "ms excel", "powerbi"]),
                    # Mentions python3 and ML.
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
    assert normalize_skill("data analytics") == "Analytics"
    assert is_generic_skill("Analytics") is True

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
    counts = [item["count"] for item in res["skills"]]
    assert counts == sorted(counts, reverse=True)


def test_generic_terms_filtered_and_r_word_boundary():
    # 'Reporting', 'Oracle', 'Google' must NOT match 'R' or 'Go'.
    matched = extract_skills_keywords(
        "Senior Reporting Analyst",
        "Work in Oracle Data Analytics, Data Science, AI, and Google workspace.",
    )
    assert "R" not in matched
    assert "Go" not in matched
    assert "Analytics" not in matched
    assert "AI" not in matched

    # Explicit 'R' and 'Go' with word boundaries DO match.
    matched_explicit = extract_skills_keywords(
        "Quantitative Analyst",
        "Required: Python, R, SQL, and Go for backend pipelines.",
    )
    assert {"Python", "R", "SQL", "Go"}.issubset(matched_explicit)


def test_hybrid_union_llm_plus_keywords_counts_once_and_filters_generics(monkeypatch):
    """Fake LLM batch + keyword union merges without double-counting and drops generics."""

    class _FakeStructured:
        def invoke(self, _messages):
            return SkillExtractionBatch(
                items=[
                    PostingSkills(
                        posting_id="1",
                        skills=["Analytics", "AI", "Data Science", "Reporting", "dbt", "py"],
                    )
                ]
            )

    class _FakeLLM:
        def with_structured_output(self, _schema):
            return _FakeStructured()

    monkeypatch.setattr(skill_analysis, "get_llm", lambda: _FakeLLM())

    postings = [
        {
            "id": "1",
            "title": "Data Analyst",
            "description": "Python, SQL, Power BI, and Excel required for ETL.",
        }
    ]
    res = analyze_skills(postings)

    by_skill = res["by_skill"]
    assert "Analytics" not in by_skill
    assert "AI" not in by_skill
    assert "Data Science" not in by_skill
    assert "Reporting" not in by_skill
    for expected in ("Python", "SQL", "Power BI", "Excel", "ETL", "dbt"):
        assert by_skill[expected]["count"] == 1
        assert by_skill[expected]["posting_ids"] == ["1"]

    assert any(
        "truncated snippets" in n.lower() and "characters on average" in n.lower() and "lower bound" in n.lower()
        for n in res["notes"]
    )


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

    assert attempts["n"] == 2
    assert res["batches"] == 1
    assert any("keyword fallback" in note.lower() for note in res["notes"])
    assert res["by_skill"]["Python"]["count"] == 1
    assert res["by_skill"]["PostgreSQL"]["count"] == 1
    assert res["by_skill"]["Power BI"]["count"] == 1
    assert res["by_skill"]["SQL"]["count"] == 1
    assert res["by_skill"]["Excel"]["count"] == 1


def test_dotnet_normalization_and_standalone_c_matching():
    """Verify .NET keeps its leading dot (never bare 'NET') and standalone C avoids false positives."""
    for raw in (".NET", "NET", "net", "dotnet", ".net core", "asp.net", "(.NET)"):
        assert normalize_skill(raw) == ".NET"
        assert normalize_skill(raw) != "NET"

    kw_dotnet = extract_skills_keywords(
        "Senior .NET Developer",
        "Build services in .NET Core and ASP.NET with net compensation bonus.",
    )
    assert ".NET" in kw_dotnet
    assert "NET" not in kw_dotnet

    kw_plain_net = extract_skills_keywords(
        "Finance Analyst",
        "Calculate net revenue and net salary payouts.",
    )
    assert ".NET" not in kw_plain_net
    assert "NET" not in kw_plain_net

    # Standalone C matches only in language-list or explicit language context
    for positive in (
        "Systems work with C/C++",
        "Required skills: C, C++, Python",
        "Embedded firmware written in C and Python",
    ):
        matched = extract_skills_keywords("Software Engineer", positive)
        assert "C" in matched, f"Expected 'C' in {positive!r}"

    # False-positive strings must NOT trigger 'C'
    for negative in (
        "Must meet Grade C compliance standards.",
        "Present roadmaps to C-level stakeholders and ABC Corp.",
        "Experience with Objective-C or C# only.",
    ):
        matched = extract_skills_keywords("Engineer", negative)
        assert "C" not in matched, f"Unexpected 'C' match in {negative!r}"


def test_oci_alias_expands_to_oracle_cloud_infrastructure():
    """'OCI' normalizes and keyword-matches as 'Oracle Cloud Infrastructure (OCI)'."""
    for raw in ("OCI", "oci", "Oracle Cloud", "Oracle Cloud Infrastructure"):
        assert normalize_skill(raw) == "Oracle Cloud Infrastructure (OCI)"

    matched = extract_skills_keywords(
        "Software Engineer",
        "Deploy distributed microservices on OCI with Kubernetes and Java.",
    )
    assert "Oracle Cloud Infrastructure (OCI)" in matched
    assert "OCI" not in matched
