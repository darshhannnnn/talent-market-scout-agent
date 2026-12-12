"""Offline tests for MarketBrief schema, confidence, outlook, write_brief, and render_outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import app.graph.nodes as graph_nodes
from app.schemas.market_brief import (
    BriefNarrative,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from app.services.confidence import compute_confidence
from app.services.outlook import compute_hiring_outlook


def _sample_run_notes(analysed: int = 50, data_limited: bool = False) -> RunNotes:
    return RunNotes(
        original_request="Data Analyst, Bangalore",
        postings_fetched=60,
        postings_analysed=analysed,
        data_limited=data_limited,
    )


def _sample_recommendations() -> Recommendations:
    return Recommendations(
        job_title="Data Analyst",
        salary_band=SalaryBand(
            min=800_000,
            max=1_400_000,
            currency="INR",
            period="annual",
            basis="IQR from 10 disclosed postings",
        ),
        top_skills=["SQL", "Python", "Power BI"],
    )


def _sample_insights(n: int = 10) -> list[Insight]:
    return [
        Insight(text="Demand insight.", confidence="Medium", confidence_reason="n=10", n_postings=n, metric="demand"),
        Insight(text="Recency insight.", confidence="Medium", confidence_reason="n=10", n_postings=n, metric="recency"),
        Insight(text="Salary insight.", confidence="Low", confidence_reason="n=6", n_postings=6, metric="salary"),
    ]


def test_market_brief_schema_validation_rejects_invalid_values():
    # Bad outlook rating
    with pytest.raises(ValidationError):
        HiringOutlook(rating="Impossible", reason="bad")

    # Bad salary band (min > max)
    with pytest.raises(ValidationError):
        SalaryBand(min=200_000, max=100_000, currency="INR", basis="bad")

    # Bad summary sentence count (only 1 sentence)
    with pytest.raises(ValidationError):
        MarketBrief(
            summary="Only one sentence here.",
            insights=_sample_insights(),
            recommendations=_sample_recommendations(),
            hiring_outlook=HiringOutlook(rating="Competitive", reason="Active demand."),
            run_notes=_sample_run_notes(50),
            generated_at="2026-12-12T00:00:00+00:00",
        )

    # n_postings > postings_analysed rejected
    with pytest.raises(ValidationError):
        MarketBrief(
            summary="First sentence. Second sentence.",
            insights=_sample_insights(n=60),
            recommendations=_sample_recommendations(),
            hiring_outlook=HiringOutlook(rating="Competitive", reason="Active demand."),
            run_notes=_sample_run_notes(50),
            generated_at="2026-12-12T00:00:00+00:00",
        )


def test_confidence_thresholds_and_data_limited_cap():
    # High: >= 30 and >= 40% coverage
    lvl, _ = compute_confidence(35, 60, data_limited=False)
    assert lvl == "High"

    # Medium: 10-29
    lvl_med, _ = compute_confidence(15, 60, data_limited=False)
    assert lvl_med == "Medium"

    # Low: salary n_disclosed=6 (< 10), even when total_analysed=63
    lvl_sal, reason_sal = compute_confidence(6, 63, data_limited=False)
    assert lvl_sal == "Low"
    assert "6" in reason_sal

    # data_limited caps High at Medium
    lvl_capped, reason_capped = compute_confidence(35, 40, data_limited=True)
    assert lvl_capped == "Medium"
    assert "data_limited" in reason_capped


def test_outlook_three_distinct_scenarios():
    # 1. Favourable: ample volume (>=30), low recency share (<0.45), modest dispersion (<1.35)
    favourable = compute_hiring_outlook(
        {
            "demand": {
                "relevant_count": 45,
                "unique_employer_count": 15,
                "recency": {"within_14_days": 10, "median_age_days": 18.0},
            },
            "compensation": {"n_disclosed": 10, "q1": 1_000_000, "q3": 1_200_000},
            "skills": {"skills": [{"skill": "SQL", "count": 15}]},
        }
    )
    assert favourable["rating"] == "Favourable"

    # 2. Competitive: solid volume, active recency/dispersion, below Hard-to-fill extreme
    competitive = compute_hiring_outlook(
        {
            "demand": {
                "relevant_count": 60,
                "unique_employer_count": 25,
                "recency": {"within_14_days": 36, "median_age_days": 9.0},
            },
            "compensation": {"n_disclosed": 8, "q1": 1_000_000, "q3": 1_400_000},
            "skills": {"skills": [{"skill": "SQL", "count": 20}]},
        }
    )
    assert competitive["rating"] == "Competitive"

    # 3. Hard to fill: scarce / specialized niche (<10 postings)
    hard_to_fill = compute_hiring_outlook(
        {
            "demand": {
                "relevant_count": 4,
                "unique_employer_count": 3,
                "recency": {"within_14_days": 1, "median_age_days": 25.0},
            },
            "compensation": {"n_disclosed": 0, "q1": None, "q3": None},
            "skills": {"skills": []},
        }
    )
    assert hard_to_fill["rating"] == "Hard to fill"
    assert "demand-side proxy" in hard_to_fill["reason"].lower()


def _sample_state(relevant: int = 40) -> dict:
    return {
        "request_raw": "Data Analyst, Bangalore",
        "role": "Data Analyst",
        "location": "Bangalore",
        "fetched_count": 50,
        "relevant_count": relevant,
        "data_limited": False,
        "dataset_notes": [],
        "postings": [
            {
                "id": f"p-{i}",
                "title": "Data Analyst",
                "company": f"Co-{i}",
                "location": "Bangalore",
                "salary_min": 800_000,
                "salary_max": 1_200_000,
                "salary_is_predicted": "0",
                "created": "2026-12-05T00:00:00Z",
                "redirect_url": f"https://adzuna.example/{i}",
                "raw": {"id": f"p-{i}", "extra": True},
            }
            for i in range(relevant)
        ],
        "analysis": {
            "demand": {
                "relevant_count": relevant,
                "unique_employer_count": relevant,
                "missing_company_count": 0,
                "top_employers": [{"employer": "Co-0", "count": 1, "posting_ids": ["p-0"]}],
                "recency": {"within_14_days": relevant, "median_age_days": 7.0},
            },
            "compensation": {
                "n_disclosed": 6,
                "pct_disclosed": 15.0,
                "min": 800_000.0,
                "max": 1_200_000.0,
                "median": 1_000_000.0,
                "q1": 900_000.0,
                "q3": 1_100_000.0,
                "currency": "INR",
                "period": "annual",
                "assumptions": ["Annual INR"],
            },
            "skills": {
                "batches": 1,
                "skills": [
                    {"skill": "SQL", "count": 20, "pct": 50.0, "posting_ids": []},
                    {"skill": "Python", "count": 15, "pct": 37.5, "posting_ids": []},
                ],
                "notes": ["Truncated snippets"],
            },
            "assumptions": ["Annual INR"],
            "notes": ["Truncated snippets"],
        },
        "run_notes": [],
    }


def test_write_brief_retries_malformed_and_number_mismatch_then_falls_back(monkeypatch):
    """Malformed/mismatched LLM outputs retry twice, then deterministic template fallback runs."""
    attempts = {"n": 0}
    seen_prompts: list[str] = []

    class _BadNarrativeStructured:
        def invoke(self, messages):
            attempts["n"] += 1
            seen_prompts.append(messages[-1].content)
            if attempts["n"] == 1:
                raise ValueError("malformed JSON")
            # Attempts 2 & 3: invent bogus number 999999 not in facts.
            return BriefNarrative(
                summary="First sentence with 999999. Second sentence.",
                insight_texts=["A 999999", "B", "C", "D", "E"],
                suggested_job_title="Data Analyst",
            )

    class _FakeLLM:
        def with_structured_output(self, schema):
            assert schema is BriefNarrative
            return _BadNarrativeStructured()

    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _FakeLLM())

    out = graph_nodes.write_brief(_sample_state(40))

    assert attempts["n"] == 3  # 1 initial + 2 retries
    assert "999999" in seen_prompts[2]  # Error fed back on retry
    brief = MarketBrief.model_validate(out["final_report"])
    assert len(brief.run_notes.failures) == 1
    assert any("deterministic brief" in n.lower() for n in out["run_notes"])


def test_write_brief_zero_postings_completes_cleanly(monkeypatch):
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    state = _sample_state(0)
    state["data_limited"] = True
    state["dataset_notes"] = ["No relevant postings found."]
    state["analysis"]["demand"]["top_employers"] = []
    state["analysis"]["demand"]["unique_employer_count"] = 0
    state["analysis"]["demand"]["recency"]["median_age_days"] = None
    state["analysis"]["compensation"]["n_disclosed"] = 0
    state["analysis"]["compensation"]["pct_disclosed"] = 0.0
    state["analysis"]["compensation"]["median"] = None
    state["analysis"]["compensation"]["q1"] = None
    state["analysis"]["compensation"]["q3"] = None
    state["analysis"]["skills"]["skills"] = []

    out = graph_nodes.write_brief(state)
    brief = MarketBrief.model_validate(out["final_report"])

    assert brief.run_notes.postings_analysed == 0
    assert brief.run_notes.data_limited is True
    assert brief.recommendations.salary_band.min is None
    assert "no data retrieved" in brief.summary.lower()
    assert any("salary normalization:" in lim.lower() for lim in brief.run_notes.limitations)


def test_render_outputs_json_roundtrip_and_markdown_sections(monkeypatch, tmp_path):
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: (_ for _ in ()).throw(RuntimeError("offline")))

    state = _sample_state(35)
    brief_out = graph_nodes.write_brief(state)
    state["final_report"] = brief_out["final_report"]

    rendered = graph_nodes.render_outputs(state)
    report = rendered["final_report"]

    brief_json = Path(report["brief_json_path"])
    brief_md = Path(report["brief_md_path"])
    postings_json = Path(report["postings_json_path"])

    assert brief_json.exists()
    assert brief_md.exists()
    assert postings_json.exists()

    # JSON round trip validates cleanly as MarketBrief
    roundtripped = MarketBrief.model_validate_json(brief_json.read_text(encoding="utf-8"))
    assert roundtripped.run_notes.postings_analysed == 35

    postings_data = json.loads(postings_json.read_text(encoding="utf-8"))
    assert len(postings_data) == 35
    assert postings_data[0]["raw"]["extra"] is True

    md_text = brief_md.read_text(encoding="utf-8")
    for heading in (
        "## Executive Summary",
        "## Key Insights",
        "## Recommendations",
        "## Hiring Outlook",
        "## Run Notes & Methodology",
    ):
        assert heading in md_text
    assert "**Clarification Questions:** None, request was clear" in md_text
    assert "**Clarification Answers:** None, request was clear" in md_text
    assert roundtripped.run_notes.clarification_questions == []
    assert roundtripped.run_notes.clarification_answers == []


def test_render_outputs_preserves_clarification_questions_and_answers(monkeypatch, tmp_path):
    """Clarification questions and answers appear in both brief.json and brief.md."""
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: (_ for _ in ()).throw(RuntimeError("offline")))

    state = _sample_state(35)
    state["asked_questions"] = ["Which specialization?", "Which city in Texas?"]
    state["clarification_answers"] = ["Software Engineer", "Austin"]
    brief_out = graph_nodes.write_brief(state)
    state["final_report"] = brief_out["final_report"]

    rendered = graph_nodes.render_outputs(state)
    report = rendered["final_report"]
    brief_json = Path(report["brief_json_path"])
    brief_md = Path(report["brief_md_path"])

    roundtripped = MarketBrief.model_validate_json(brief_json.read_text(encoding="utf-8"))
    assert roundtripped.run_notes.clarification_questions == [
        "Which specialization?",
        "Which city in Texas?",
    ]
    assert roundtripped.run_notes.clarification_answers == ["Software Engineer", "Austin"]

    md_text = brief_md.read_text(encoding="utf-8")
    assert "**Clarification Questions:** Which specialization?; Which city in Texas?" in md_text
    assert "**Clarification Answers:** Software Engineer; Austin" in md_text


def test_low_confidence_compensation_rejects_headline_median_and_labels_indicative(
    monkeypatch, tmp_path
):
    """Low comp/skills confidence enforces pay summary wording, retries violations, and labels indicative."""
    state = _sample_state(50)
    state["analysis"]["compensation"]["n_disclosed"] = 4
    state["analysis"]["compensation"]["pct_disclosed"] = 8.0
    # Low skill confidence (< 10 backing postings)
    state["analysis"]["skills"]["skills"] = [
        {"skill": "SQL", "count": 6, "pct": 12.0, "posting_ids": []},
        {"skill": "Python", "count": 4, "pct": 8.0, "posting_ids": []},
    ]

    attempts = {"n": 0}
    seen_feedback: list[str] = []

    class _HeadlineMedianNarrativeLLM:
        def with_structured_output(self, schema):
            assert schema is BriefNarrative

            class _Runner:
                def invoke(self, messages):
                    attempts["n"] += 1
                    seen_feedback.append(messages[-1].content)
                    return BriefNarrative(
                        summary=(
                            "Demand is steady across 50 advertised postings with median pay of INR 1,000,000. "
                            "Hiring outlook is Competitive."
                        ),
                        insight_texts=["A", "B", "C", "D", "E"],
                        suggested_job_title="Data Analyst",
                    )

            return _Runner()

    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _HeadlineMedianNarrativeLLM())
    monkeypatch.setattr(graph_nodes, "OUTPUTS_DIR", tmp_path / "outputs")

    out = graph_nodes.write_brief(state)
    assert attempts["n"] == 3  # 1 initial + 2 retries
    assert "only 4 of 50 postings disclose pay" in seen_feedback[-1].lower()

    brief = MarketBrief.model_validate(out["final_report"])
    assert "median" not in brief.summary.lower()
    assert "1,000,000" not in brief.summary
    assert "only 4 of 50 postings disclose pay" in brief.summary.lower()
    assert brief.recommendations.salary_band.basis.startswith("indicative (4 postings)")
    assert brief.recommendations.skills_note == "indicative; lower bound from truncated snippets"
    assert len(brief.run_notes.failures) == 1

    state["final_report"] = out["final_report"]
    rendered = graph_nodes.render_outputs(state)
    md_text = Path(rendered["final_report"]["brief_md_path"]).read_text(encoding="utf-8")
    assert "indicative (4 postings)" in md_text
    assert "**Top Skills (indicative; lower bound from truncated snippets):**" in md_text


def test_low_confidence_compensation_accepts_compliant_summary_and_unlabeled_when_high(
    monkeypatch,
):
    """Compliant Low-comp summary passes on attempt 1; N>=10 comp and Medium+ skills omit indicative labels."""
    state_low = _sample_state(50)
    state_low["analysis"]["compensation"]["n_disclosed"] = 4

    class _CompliantLowLLM:
        def with_structured_output(self, _schema):
            class _Runner:
                def invoke(self, _messages):
                    return BriefNarrative(
                        summary=(
                            "Advertised demand for Data Analyst in Bangalore spans 50 postings, "
                            "while only 4 of 50 postings disclose pay. "
                            "Hiring outlook is Competitive."
                        ),
                        insight_texts=["A", "B", "C", "D", "E"],
                        suggested_job_title="Data Analyst",
                    )

            return _Runner()

    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _CompliantLowLLM())
    out_low = graph_nodes.write_brief(state_low)
    brief_low = MarketBrief.model_validate(out_low["final_report"])
    assert "only 4 of 50 postings disclose pay" in brief_low.summary.lower()
    assert brief_low.run_notes.failures == []

    # When N >= 10 and skills confidence is Medium/High, indicative labels are absent
    state_high = _sample_state(50)
    state_high["analysis"]["compensation"]["n_disclosed"] = 12
    state_high["analysis"]["skills"]["skills"] = [
        {"skill": "SQL", "count": 25, "pct": 50.0, "posting_ids": []},
    ]
    monkeypatch.setattr(graph_nodes, "get_llm", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    out_high = graph_nodes.write_brief(state_high)
    brief_high = MarketBrief.model_validate(out_high["final_report"])
    assert "indicative" not in brief_high.recommendations.salary_band.basis.lower()
    assert brief_high.recommendations.skills_note is None


@pytest.mark.parametrize("bad_word", ["highly", "extremely", "very", "intensely"])
def test_write_brief_rejects_unsupported_intensity_words_retries_and_falls_back(
    monkeypatch, bad_word
):
    """Summary intensity adverbs unsupported by 'Competitive' outlook trigger retries then fallback."""
    state = _sample_state(50)
    state["analysis"]["compensation"]["n_disclosed"] = 12
    attempts = {"n": 0}
    seen_prompts: list[str] = []

    class _IntenseNarrativeLLM:
        def with_structured_output(self, _schema):
            class _Runner:
                def invoke(self, messages):
                    attempts["n"] += 1
                    seen_prompts.append(messages[-1].content)
                    return BriefNarrative(
                        summary=(
                            f"The Bangalore Data Analyst market is {bad_word} competitive with 50 advertised postings. "
                            "Hiring outlook is Competitive."
                        ),
                        insight_texts=["A", "B", "C", "D", "E"],
                        suggested_job_title="Data Analyst",
                    )

            return _Runner()

    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _IntenseNarrativeLLM())
    out = graph_nodes.write_brief(state)

    assert attempts["n"] == 3  # 1 initial + 2 retries
    assert bad_word in seen_prompts[-1].lower()
    brief = MarketBrief.model_validate(out["final_report"])
    assert brief.hiring_outlook.rating == "Competitive"
    assert bad_word not in brief.summary.lower()
    assert len(brief.run_notes.failures) == 1


def test_write_brief_allows_intensity_word_when_outlook_is_hard_to_fill(monkeypatch):
    """'Hard to fill' outlook supports intensity phrasing in summary without rejection."""
    state = _sample_state(4)
    state["data_limited"] = True
    state["analysis"]["demand"]["unique_employer_count"] = 3
    state["analysis"]["compensation"]["n_disclosed"] = 0
    state["analysis"]["compensation"]["pct_disclosed"] = 0.0
    state["analysis"]["compensation"]["median"] = None
    state["analysis"]["compensation"]["q1"] = None
    state["analysis"]["compensation"]["q3"] = None
    state["analysis"]["skills"]["skills"] = [
        {"skill": "SQL", "count": 2, "pct": 50.0, "posting_ids": []},
    ]

    class _HardToFillLLM:
        def with_structured_output(self, _schema):
            class _Runner:
                def invoke(self, _messages):
                    return BriefNarrative(
                        summary=(
                            "Data-limited market with 4 advertised Data Analyst postings reflects a "
                            "highly constrained Hard to fill outlook. "
                            "Only 0 of 4 postings disclose pay."
                        ),
                        insight_texts=["A", "B", "C", "D", "E"],
                        suggested_job_title="Data Analyst",
                    )

            return _Runner()

    monkeypatch.setattr(graph_nodes, "get_llm", lambda: _HardToFillLLM())
    out = graph_nodes.write_brief(state)
    brief = MarketBrief.model_validate(out["final_report"])
    assert brief.hiring_outlook.rating == "Hard to fill"
    assert "highly" in brief.summary.lower()
    assert brief.run_notes.failures == []
