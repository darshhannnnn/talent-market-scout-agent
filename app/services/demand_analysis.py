"""Pure-Python demand, recency, and employer concentration analysis."""

from __future__ import annotations

import re
import statistics
from datetime import datetime, timezone
from typing import Any

_LEGAL_SUFFIXES: frozenset[str] = frozenset(
    {
        "inc",
        "incorporated",
        "llc",
        "ltd",
        "limited",
        "pvt",
        "private",
        "corp",
        "corporation",
        "co",
        "company",
        "llp",
        "plc",
        "gmbh",
        "sa",
        "bv",
        "ag",
    }
)


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_employer_name(name: str) -> str:
    """Normalize employer strings by stripping punctuation and trailing legal suffixes."""
    tokens = re.findall(r"[a-z0-9]+", name.lower())
    while tokens and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def analyze_demand(
    postings: list[dict[str, Any]],
    *,
    reference_date: datetime | None = None,
) -> dict[str, Any]:
    """Compute posting count, recency buckets, median age, and top 10 hiring employers."""
    now = reference_date or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    relevant_ids = [str(p["id"]) for p in postings if p.get("id") is not None]

    ages_days: list[float] = []
    within_7_ids: list[str] = []
    within_14_ids: list[str] = []
    within_30_ids: list[str] = []
    dated_ids: list[str] = []
    missing_date_ids: list[str] = []

    employer_buckets: dict[str, dict[str, Any]] = {}
    missing_company_ids: list[str] = []

    for idx, posting in enumerate(postings):
        pid = str(posting.get("id") if posting.get("id") is not None else f"idx-{idx}")

        created_dt = _parse_iso_datetime(posting.get("created"))
        if created_dt is None:
            missing_date_ids.append(pid)
        else:
            age_days = max(0.0, (now - created_dt).total_seconds() / 86400.0)
            ages_days.append(age_days)
            dated_ids.append(pid)
            if age_days <= 7.0:
                within_7_ids.append(pid)
            if age_days <= 14.0:
                within_14_ids.append(pid)
            if age_days <= 30.0:
                within_30_ids.append(pid)

        company = posting.get("company")
        if isinstance(company, dict):
            company = company.get("display_name")
        company_str = str(company).strip() if company is not None else ""
        norm_emp = normalize_employer_name(company_str) if company_str else ""
        if not norm_emp:
            missing_company_ids.append(pid)
        else:
            bucket = employer_buckets.setdefault(
                norm_emp,
                {"display_names": [], "posting_ids": []},
            )
            bucket["display_names"].append(company_str)
            bucket["posting_ids"].append(pid)

    top_employers: list[dict[str, Any]] = []
    for norm_emp, bucket in employer_buckets.items():
        # Prefer the cleanest/shortest non-uppercase display name, or first seen.
        names = bucket["display_names"]
        display_name = min(names, key=lambda n: (n.isupper(), len(n), n))
        top_employers.append(
            {
                "employer": display_name,
                "normalized_key": norm_emp,
                "count": len(bucket["posting_ids"]),
                "posting_ids": bucket["posting_ids"],
            }
        )
    top_employers.sort(key=lambda item: (-item["count"], item["employer"].lower()))
    unique_employer_count = len(top_employers)
    top_employers = top_employers[:10]

    median_age = round(statistics.median(ages_days), 2) if ages_days else None

    return {
        "relevant_count": len(postings),
        "posting_ids": relevant_ids,
        "recency": {
            "within_7_days": len(within_7_ids),
            "within_7_days_ids": within_7_ids,
            "within_14_days": len(within_14_ids),
            "within_14_days_ids": within_14_ids,
            "within_30_days": len(within_30_ids),
            "within_30_days_ids": within_30_ids,
            "median_age_days": median_age,
            "dated_count": len(dated_ids),
            "dated_posting_ids": dated_ids,
            "missing_date_count": len(missing_date_ids),
            "missing_date_posting_ids": missing_date_ids,
        },
        "top_employers": top_employers,
        "unique_employer_count": unique_employer_count,
        "missing_company_count": len(missing_company_ids),
        "missing_company_posting_ids": missing_company_ids,
    }
