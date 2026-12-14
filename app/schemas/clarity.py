"""Pydantic schemas for intake parsing, clarity assessment, and clarification updates."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, model_validator

_WORK_MODE_PATTERN = re.compile(
    r"\b(work\s+from\s+home|wfh|remote|hybrid|on[-\s]?site)\b",
    re.IGNORECASE,
)

_WORK_MODE_NORMALIZE = {
    "remote": "remote",
    "wfh": "remote",
    "work from home": "remote",
    "hybrid": "hybrid",
    "onsite": "onsite",
    "on-site": "onsite",
    "on site": "onsite",
}


def _normalize_work_mode(value: str | None) -> str | None:
    """Normalize work_mode labels to lowercase canonical strings when recognized."""
    if not value:
        return None
    cleaned = re.sub(r"\s+", " ", value.strip().lower())
    return _WORK_MODE_NORMALIZE.get(cleaned, value.strip())


def _clean_location_and_work_mode(
    location: str | None, work_mode: str | None
) -> tuple[str | None, str | None]:
    """Strip work-mode terms from location and move them into work_mode if unset."""
    normalized_mode = _normalize_work_mode(work_mode)
    if not location:
        return None, normalized_mode

    extracted_mode: str | None = None

    def _capture_mode(match: re.Match[str]) -> str:
        nonlocal extracted_mode
        token = re.sub(r"\s+", " ", match.group(1).lower())
        extracted_mode = _WORK_MODE_NORMALIZE.get(token, token)
        return " "

    stripped = _WORK_MODE_PATTERN.sub(_capture_mode, location)
    # Clean leftover separators like "( )", trailing/leading commas, hyphens, or slashes.
    stripped = re.sub(r"\(\s*\)", " ", stripped)
    stripped = re.sub(r"\s*[,/|;\-]+\s*$", "", stripped)
    stripped = re.sub(r"^\s*[,/|;\-]+\s*", "", stripped)
    stripped = re.sub(r"\s*,\s*,\s*", ", ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip(" ,/|;-")

    final_location = stripped or None
    final_mode = normalized_mode or extracted_mode
    return final_location, final_mode


class IntakeParse(BaseModel):
    """Structured parse of an initial raw job-market search request."""

    role: str | None = Field(
        default=None,
        description="Target job title/role extracted from the request.",
    )
    location: str | None = Field(
        default=None,
        description="Geographic place only (city, metro, state, or country). Never include work-mode words.",
    )
    seniority: str | None = Field(
        default=None,
        description="Target seniority level if mentioned (e.g., Junior, Mid, Senior, Staff).",
    )
    work_mode: str | None = Field(
        default=None,
        description="Preferred work arrangement if mentioned (remote, hybrid, or onsite).",
    )
    currency: str | None = Field(
        default=None,
        description=(
            "Preferred salary currency ISO code ONLY when explicitly requested by the user "
            "(e.g., 'in USD', 'salary in INR'). Leave null if omitted or only implied by location."
        ),
    )
    currency_explicit: bool = Field(
        default=False,
        description=(
            "True ONLY when the user explicitly asked for a salary currency; "
            "False if omitted or inferred from location."
        ),
    )
    default_country: str | None = Field(
        default=None,
        description=(
            "Explicit two-letter lowercase Adzuna country code ONLY when explicitly requested by the user "
            "(e.g., 'country gb', 'default country us'). Leave null if only implied by city or state."
        ),
    )
    country_explicit: bool = Field(
        default=False,
        description=(
            "True ONLY when the user explicitly requested a country code/preference; "
            "False if inferred from location or omitted."
        ),
    )

    @model_validator(mode="after")
    def _sanitize_location_and_work_mode(self) -> IntakeParse:
        self.location, self.work_mode = _clean_location_and_work_mode(
            self.location, self.work_mode
        )
        return self


class ClarityAssessment(BaseModel):
    """Structured clarity decision, extracted fields, and follow-up questions."""

    is_clear: bool = Field(
        description="True only when both role and location are specific enough to search a jobs API."
    )
    role: str | None = Field(
        default=None,
        description="Specific target job title/role extracted from the request or answers.",
    )
    location: str | None = Field(
        default=None,
        description="Geographic place only (city, metro, state, or country). Never include work-mode words.",
    )
    seniority: str | None = Field(
        default=None,
        description="Target seniority level if mentioned (e.g., Junior, Mid, Senior, Staff).",
    )
    work_mode: str | None = Field(
        default=None,
        description="Preferred work arrangement if mentioned (remote, hybrid, or onsite).",
    )
    currency: str | None = Field(
        default=None,
        description=(
            "Preferred salary currency ISO code ONLY when explicitly requested by the user "
            "(e.g., 'in USD', 'salary in INR'). Leave null if omitted or only implied by location."
        ),
    )
    currency_explicit: bool = Field(
        default=False,
        description=(
            "True ONLY when the user explicitly asked for a salary currency; "
            "False if omitted or inferred from location."
        ),
    )
    default_country: str | None = Field(
        default=None,
        description=(
            "Explicit two-letter lowercase Adzuna country code ONLY when explicitly requested by the user "
            "(e.g., 'country gb', 'default country us'). Leave null if only implied by city or state."
        ),
    )
    country_explicit: bool = Field(
        default=False,
        description=(
            "True ONLY when the user explicitly requested a country code/preference; "
            "False if inferred from location or omitted."
        ),
    )
    has_conflict: bool = Field(
        default=False,
        description=(
            "True if any clarification answer contradicts or does not fit the original request "
            "(e.g., a city outside the originally stated state or country, or an unrelated discipline)."
        ),
    )
    conflicts: list[str] = Field(
        default_factory=list,
        description="Descriptions of conflicts noting original value, answer given, and value used.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 targeted clarification questions when is_clear is False.",
    )

    @model_validator(mode="after")
    def _sanitize_location_and_work_mode(self) -> ClarityAssessment:
        self.location, self.work_mode = _clean_location_and_work_mode(
            self.location, self.work_mode
        )
        return self
