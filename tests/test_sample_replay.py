"""Real-data replay and reduced-batch-size verification tests against saved sample runs (offline)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

import app.services.skill_analysis as skill_analysis
from app.services.demand_analysis import analyze_demand
from app.services.salary_analysis import analyze_salaries
from app.services.skill_analysis import SkillExtractionBatch, analyze_skills

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


class _EmptySkillsLLM:
    """Offline stub returning no extra LLM skills so analyze_skills runs pure keyword matching."""

    def with_structured_output(self, schema):
        assert schema is SkillExtractionBatch

        class _Runner:
            def invoke(self, _messages):
                return SkillExtractionBatch(items=[])

        return _Runner()


@pytest.mark.parametrize(
    ("sample_name", "country"),
    [
        ("clear_request", "in"),
        ("ambiguous_request", "us"),
    ],
)
def test_replay_real_sample_postings_matches_brief_metrics(monkeypatch, sample_name, country):
    """Recompute demand, salary, and keyword skill stats from postings.json and verify against brief.json."""
    sample_dir = SAMPLES_DIR / sample_name
    postings = json.loads((sample_dir / "postings.json").read_text(encoding="utf-8"))
    brief = json.loads((sample_dir / "brief.json").read_text(encoding="utf-8"))

    ref_dt = datetime.fromisoformat(brief["generated_at"])
    demand = analyze_demand(postings, reference_date=ref_dt)
    comp = analyze_salaries(postings, country=country)

    insights = {ins["metric"]: ins for ins in brief["insights"]}
    run_notes = brief["run_notes"]

    # Demand & recency traceability
    assert demand["relevant_count"] == run_notes["postings_analysed"]
    assert demand["relevant_count"] == insights["demand_volume"]["n_postings"]
    assert demand["recency"]["within_14_days"] == insights["recency_14d"]["n_postings"]
    assert f"median age {demand['recency']['median_age_days']} days" in insights["recency_14d"]["text"]

    # Employer count & top employer traceability
    top_emp = demand["top_employers"][0]
    assert (
        f"Demand spans {demand['unique_employer_count']} unique employers, "
        f"led by {top_emp['employer']} with {top_emp['count']} postings."
    ) == insights["employer_breadth"]["text"]

    # Compensation traceability (n_disclosed, Q1, Q3, median, predicted-excluded)
    assert comp["n_disclosed"] == insights["compensation"]["n_postings"]
    assert comp["q1"] == brief["recommendations"]["salary_band"]["min"]
    assert comp["q3"] == brief["recommendations"]["salary_band"]["max"]
    assert comp["currency"] == brief["recommendations"]["salary_band"]["currency"]
    if insights["compensation"]["confidence"] != "Low":
        assert f"median {comp['currency']} {comp['median']:,.0f}" in insights["compensation"]["text"]
        assert f"Q1 {comp['q1']:,.0f} to Q3 {comp['q3']:,.0f}" in insights["compensation"]["text"]
    assert any(
        f"and {comp['excluded_predicted_count']} predicted excluded." in lim
        for lim in run_notes["limitations"]
    )

    # Keyword-only skill path also computes exact description snippet length reported in limitations
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: _EmptySkillsLLM())
    skills_res = analyze_skills(postings)
    assert skills_res["total_analysed"] == run_notes["postings_analysed"]
    assert any(
        f"about {skills_res['avg_description_chars']} characters on average" in lim
        for lim in run_notes["limitations"]
    )


@pytest.mark.parametrize("sample_name", ["clear_request", "ambiguous_request"])
def test_replay_skill_batching_with_batch_size_20_matches_single_batch(monkeypatch, sample_name):
    """Chunking real sample postings with BATCH_SIZE=20 matches single-batch counts with zero double counting."""
    sample_dir = SAMPLES_DIR / sample_name
    postings = json.loads((sample_dir / "postings.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(skill_analysis, "get_llm", lambda: _EmptySkillsLLM())

    single = analyze_skills(postings)
    assert single["batches"] == 1

    monkeypatch.setattr(skill_analysis, "BATCH_SIZE", 20)
    batched = analyze_skills(postings)

    expected_batches = (single["total_analysed"] + 19) // 20
    assert expected_batches > 1
    assert batched["batches"] == expected_batches
    assert batched["total_analysed"] == single["total_analysed"]
    assert batched["by_skill"] == single["by_skill"]
    assert batched["skills"] == single["skills"]

    for skill_name, stats in batched["by_skill"].items():
        pids = stats["posting_ids"]
        assert len(pids) == len(set(pids)) == stats["count"], f"Duplicate ID for {skill_name}"
