"""Pydantic v2 schemas for the structured MarketBrief deliverable."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?:\s+|$)")


class Insight(BaseModel):
    """Single data-backed market insight with posting-level confidence."""

    text: str
    confidence: Literal["High", "Medium", "Low"]
    confidence_reason: str
    n_postings: int = Field(ge=0)
    metric: str


class SalaryBand(BaseModel):
    """Recommended annual compensation range."""

    min: float | None = None
    max: float | None = None
    currency: str
    period: str = "annual"
    basis: str

    @model_validator(mode="after")
    def _validate_band_order(self) -> SalaryBand:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"salary_band min ({self.min}) cannot exceed max ({self.max})")
        return self


class Recommendations(BaseModel):
    """Actionable recruiting recommendations derived from market analysis."""

    job_title: str
    salary_band: SalaryBand
    top_skills: list[str] = Field(default_factory=list)
    skills_note: str | None = None


class HiringOutlook(BaseModel):
    """Rule-based demand-side hiring outlook rating and one-line rationale."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str

    @field_validator("reason")
    @classmethod
    def _single_line_reason(cls, value: str) -> str:
        cleaned = " ".join(value.splitlines()).strip()
        if not cleaned:
            raise ValueError("HiringOutlook reason must not be empty")
        return cleaned


class RunNotes(BaseModel):
    """Audit trail capturing request clarification, sample sizes, and caveats."""

    original_request: str
    clarification_questions: list[str] = Field(default_factory=list)
    clarification_answers: list[str] = Field(default_factory=list)
    postings_fetched: int = Field(ge=0)
    postings_analysed: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    data_limited: bool = False


class BriefNarrative(BaseModel):
    """Narrative-only LLM structured output (facts/numbers supplied by Python)."""

    summary: str
    insight_texts: list[str] = Field(min_length=3, max_length=8)
    suggested_job_title: str


class MarketBrief(BaseModel):
    """Validated final talent market brief deliverable."""

    summary: str
    insights: list[Insight] = Field(min_length=3, max_length=8)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    generated_at: str

    @field_validator("summary")
    @classmethod
    def _validate_summary_sentences(cls, value: str) -> str:
        text = value.strip()
        parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not (2 <= len(parts) <= 3):
            raise ValueError(
                f"summary must contain 2 to 3 sentences, got {len(parts)}"
            )
        return text

    @model_validator(mode="after")
    def _validate_insight_counts(self) -> MarketBrief:
        analysed = self.run_notes.postings_analysed
        for insight in self.insights:
            if insight.n_postings > analysed:
                raise ValueError(
                    f"insight '{insight.metric}' n_postings ({insight.n_postings}) "
                    f"exceeds postings_analysed ({analysed})"
                )
        return self
