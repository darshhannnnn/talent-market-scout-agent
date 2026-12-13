"""Pydantic schema for structured job search planning."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class SearchPlan(BaseModel):
    """Structured search plan produced by plan_search for Adzuna job retrieval."""

    country: str = Field(
        description="Two-letter Adzuna country code inferred from location (e.g., 'in', 'us', 'gb')."
    )
    title_variants: list[str] = Field(
        min_length=1,
        max_length=6,
        description=(
            "3 to 5 job title / keyword query variants. "
            "Include seniority and work_mode keywords directly in variants when specified, "
            "because Adzuna has no dedicated seniority or work_mode API filter."
        ),
    )
    location: str = Field(
        description="Geographic location string passed to Adzuna's 'where' parameter."
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        description="Maximum posting age in days passed to Adzuna's max_days_old parameter.",
    )
    target_postings: int = Field(
        default=100,
        ge=1,
        description="Target number of postings to accumulate across tool calls.",
    )
    work_mode: str | None = Field(
        default=None,
        description="Preferred work arrangement (remote, hybrid, onsite) if specified.",
    )
    seniority: str | None = Field(
        default=None,
        description="Target seniority level if specified.",
    )
    broadening_level: int = Field(
        default=0,
        ge=0,
        description="Current search broadening retry level (0 = initial plan).",
    )

    @field_validator("country")
    @classmethod
    def _normalize_country(cls, value: str) -> str:
        cleaned = value.strip().lower()
        return cleaned or "in"
