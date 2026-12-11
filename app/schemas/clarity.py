"""Pydantic schema for request clarity assessment and clarification extraction."""

from __future__ import annotations

from pydantic import BaseModel, Field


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
        description="Specific target city, metro, country, or remote designation.",
    )
    seniority: str | None = Field(
        default=None,
        description="Target seniority level if mentioned (e.g., Junior, Mid, Senior, Staff).",
    )
    work_mode: str | None = Field(
        default=None,
        description="Preferred work arrangement if mentioned (remote, hybrid, onsite).",
    )
    currency: str | None = Field(
        default=None,
        description="Preferred salary currency code if mentioned or implied (e.g., USD, INR).",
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
