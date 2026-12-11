"""Adzuna Jobs API search tool for LangChain tool-calling agents."""

from __future__ import annotations

import time
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.config import ConfigError, load_adzuna_settings

_ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
_REQUEST_TIMEOUT_SECONDS = 20.0
_MAX_ATTEMPTS = 3
_BACKOFF_BASE_SECONDS = 1.0


class SearchJobsInput(BaseModel):
    """Validated arguments for querying the Adzuna job search API."""

    what: str = Field(description="Job title or keyword query string.")
    where: str = Field(description="Target city, metro area, state, or region.")
    country: str = Field(
        default="in",
        min_length=2,
        max_length=2,
        description="Two-letter lowercase Adzuna country code (e.g. 'in', 'us', 'gb').",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        description="Maximum age of job postings in days.",
    )
    page: int = Field(
        default=1,
        ge=1,
        description="1-based Adzuna results page number.",
    )
    results_per_page: int = Field(
        default=50,
        ge=1,
        le=50,
        description="Number of results per page (maximum 50).",
    )


def _normalize_record(record: Any) -> dict[str, Any] | None:
    """Extract normalized posting fields from a raw Adzuna record, or None if malformed."""
    if not isinstance(record, dict):
        return None
    record_id = record.get("id")
    title = record.get("title")
    if not record_id or not isinstance(title, str) or not title.strip():
        return None

    company_raw = record.get("company")
    if isinstance(company_raw, dict):
        company = company_raw.get("display_name")
    elif company_raw is None:
        company = None
    elif isinstance(company_raw, str):
        company = company_raw
    else:
        return None

    location_raw = record.get("location")
    if isinstance(location_raw, dict):
        location = location_raw.get("display_name")
    elif location_raw is None:
        location = None
    elif isinstance(location_raw, str):
        location = location_raw
    else:
        return None

    return {
        "id": str(record_id),
        "title": title.strip(),
        "company": company,
        "location": location,
        "salary_min": record.get("salary_min"),
        "salary_max": record.get("salary_max"),
        "salary_is_predicted": record.get("salary_is_predicted"),
        "created": record.get("created"),
        "description": record.get("description"),
        "redirect_url": record.get("redirect_url"),
        "raw": record,
    }


def _error_payload(
    *,
    error: str,
    country: str,
    page: int,
    what: str,
    where: str,
    status_code: int | None = None,
) -> dict[str, Any]:
    return {
        "ok": False,
        "status_code": status_code,
        "error": error,
        "country": country,
        "page": page,
        "what": what,
        "where": where,
        "total_count": 0,
        "returned_count": 0,
        "skipped_malformed": 0,
        "postings": [],
    }


@tool("search_jobs", args_schema=SearchJobsInput)
def search_jobs(
    what: str,
    where: str,
    country: str = "in",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> dict[str, Any]:
    """Search live job postings from the Adzuna API for a role query and location.

    Returns total_count and normalized postings with id, title, company, location,
    salary_min, salary_max, salary_is_predicted, created, description, redirect_url, and raw.
    """
    country_code = country.strip().lower()
    try:
        cfg = load_adzuna_settings()
    except ConfigError as exc:
        return _error_payload(
            error=str(exc),
            country=country_code,
            page=page,
            what=what,
            where=where,
        )

    url = f"{_ADZUNA_BASE_URL}/{country_code}/search/{page}"
    params: dict[str, Any] = {
        "app_id": cfg.adzuna_app_id,
        "app_key": cfg.adzuna_app_key,
        "what": what,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": min(max(1, results_per_page), 50),
        "content-type": "application/json",
    }

    response: httpx.Response | None = None
    last_error = "request failed"
    last_status: int | None = None

    for attempt in range(_MAX_ATTEMPTS):
        try:
            response = httpx.get(url, params=params, timeout=_REQUEST_TIMEOUT_SECONDS)
            last_status = response.status_code
            if response.status_code == 200:
                break
            if response.status_code == 429 or 500 <= response.status_code < 600:
                last_error = f"HTTP {response.status_code} from Adzuna API"
                response = None
            else:
                return _error_payload(
                    error=f"HTTP {response.status_code} from Adzuna API",
                    country=country_code,
                    page=page,
                    what=what,
                    where=where,
                    status_code=response.status_code,
                )
        except httpx.TimeoutException:
            last_error = f"Adzuna API request timed out after {_REQUEST_TIMEOUT_SECONDS:.0f}s"
            response = None
        except httpx.RequestError as exc:
            # Never log exception strings that may contain URLs with app_id/app_key query params.
            last_error = f"Adzuna network error ({type(exc).__name__})"
            response = None

        if attempt < _MAX_ATTEMPTS - 1:
            time.sleep(_BACKOFF_BASE_SECONDS * (2**attempt))

    if response is None:
        return _error_payload(
            error=last_error,
            country=country_code,
            page=page,
            what=what,
            where=where,
            status_code=last_status,
        )

    try:
        data = response.json()
    except ValueError as exc:
        return _error_payload(
            error=f"Invalid JSON from Adzuna API ({exc})",
            country=country_code,
            page=page,
            what=what,
            where=where,
            status_code=response.status_code,
        )

    raw_results = data.get("results") or []
    if not isinstance(raw_results, list):
        return _error_payload(
            error="Unexpected Adzuna response shape: 'results' is not a list",
            country=country_code,
            page=page,
            what=what,
            where=where,
            status_code=response.status_code,
        )

    postings: list[dict[str, Any]] = []
    skipped_malformed = 0
    for record in raw_results:
        normalized = _normalize_record(record)
        if normalized is None:
            skipped_malformed += 1
        else:
            postings.append(normalized)

    return {
        "ok": True,
        "status_code": response.status_code,
        "country": country_code,
        "page": page,
        "what": what,
        "where": where,
        "total_count": int(data.get("count") or 0),
        "returned_count": len(postings),
        "skipped_malformed": skipped_malformed,
        "postings": postings,
    }
