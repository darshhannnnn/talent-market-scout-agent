"""Adzuna Jobs API search tool for LangChain tool-calling agents."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.config import (
    ConfigError,
    get_adzuna_base_url,
    is_fresh_adzuna_allowed,
    is_hosted_demo,
    load_adzuna_cache_settings,
    load_adzuna_settings,
)

_ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
_REQUEST_TIMEOUT_SECONDS = 20.0
_MAX_ATTEMPTS = 3
_BACKOFF_BASE_SECONDS = 1.0
CACHE_DIR: Path = Path(__file__).resolve().parent.parent.parent / ".cache" / "adzuna"
DEMO_CACHE_DIR: Path = Path(__file__).resolve().parent.parent.parent / "demo_cache" / "adzuna"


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


def _cache_key(
    *,
    country: str,
    what: str,
    where: str,
    max_days_old: int,
    page: int,
    results_per_page: int,
) -> str:
    payload = json.dumps(
        {
            "country": country.strip().lower(),
            "what": what.strip(),
            "where": where.strip(),
            "max_days_old": int(max_days_old),
            "page": int(page),
            "results_per_page": int(results_per_page),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_cached_response(
    cache_path: Path, ttl_hours: float | None
) -> tuple[dict[str, Any], str] | None:
    if not cache_path.exists():
        return None
    try:
        cached_blob = json.loads(cache_path.read_text(encoding="utf-8"))
        fetched_at_str = str(cached_blob["fetched_at"])
        raw_response = cached_blob["response"]
        if not isinstance(raw_response, dict):
            return None
        if ttl_hours is not None:
            fetched_dt = datetime.fromisoformat(fetched_at_str.replace("Z", "+00:00"))
            if fetched_dt.tzinfo is None:
                fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
            age_seconds = (datetime.now(timezone.utc) - fetched_dt).total_seconds()
            if age_seconds > ttl_hours * 3600.0:
                return None
        return raw_response, fetched_at_str
    except Exception:
        return None


def _write_cached_response(
    cache_path: Path,
    raw_response: dict[str, Any],
    fetched_at_str: str,
    query_meta: dict[str, Any],
) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "fetched_at": fetched_at_str,
                    "query": query_meta,
                    "response": raw_response,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        # Cache write errors must never break job retrieval.
        pass


def _build_success_payload(
    *,
    data: dict[str, Any],
    country_code: str,
    page: int,
    what: str,
    where: str,
    cached: bool,
    fetched_at: str,
) -> dict[str, Any]:
    raw_results = data.get("results") or []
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
        "status_code": 200,
        "country": country_code,
        "page": page,
        "what": what,
        "where": where,
        "cached": cached,
        "fetched_at": fetched_at,
        "total_count": int(data.get("count") or 0),
        "returned_count": len(postings),
        "skipped_malformed": skipped_malformed,
        "postings": postings,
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
    capped_rpp = min(max(1, results_per_page), 50)
    cache_enabled, ttl_hours = load_adzuna_cache_settings()
    cache_digest = _cache_key(
        country=country_code,
        what=what,
        where=where,
        max_days_old=max_days_old,
        page=page,
        results_per_page=capped_rpp,
    )
    cache_path = CACHE_DIR / f"{cache_digest}.json"
    demo_cache_path = DEMO_CACHE_DIR / f"{cache_digest}.json"
    hosted = is_hosted_demo()

    if cache_enabled:
        hit = _read_cached_response(cache_path, ttl_hours)
        if hit is not None:
            cached_data, cached_fetched_at = hit
            return _build_success_payload(
                data=cached_data,
                country_code=country_code,
                page=page,
                what=what,
                where=where,
                cached=True,
                fetched_at=cached_fetched_at,
            )

    if cache_enabled or hosted:
        demo_hit = _read_cached_response(demo_cache_path, None)
        if demo_hit is not None:
            cached_data, cached_fetched_at = demo_hit
            return _build_success_payload(
                data=cached_data,
                country_code=country_code,
                page=page,
                what=what,
                where=where,
                cached=True,
                fetched_at=cached_fetched_at,
            )

    if hosted and not is_fresh_adzuna_allowed():
        return _error_payload(
            error="This hosted demo only runs the saved queries; run the project locally for new searches",
            country=country_code,
            page=page,
            what=what,
            where=where,
        )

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

    base_url = get_adzuna_base_url()
    url = f"{base_url}/{country_code}/search/{page}"
    params: dict[str, Any] = {
        "app_id": cfg.adzuna_app_id,
        "app_key": cfg.adzuna_app_key,
        "what": what,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": capped_rpp,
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
            last_error = f"Adzuna API request timed out after {_REQUEST_TIMEOUT_SECONDS:g}s"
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

    if not isinstance(data, dict):
        return _error_payload(
            error="Unexpected Adzuna response shape: root JSON is not an object",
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

    fetched_at_str = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    # Never cache errors or empty results/failures.
    if cache_enabled and len(raw_results) > 0:
        _write_cached_response(
            cache_path,
            data,
            fetched_at_str,
            {
                "country": country_code,
                "what": what,
                "where": where,
                "max_days_old": int(max_days_old),
                "page": int(page),
                "results_per_page": capped_rpp,
            },
        )

    return _build_success_payload(
        data=data,
        country_code=country_code,
        page=page,
        what=what,
        where=where,
        cached=False,
        fetched_at=fetched_at_str,
    )
