"""Connection smoke tests for Gemini LLM and Adzuna Jobs API."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import ConfigError, load_adzuna_settings
from app.llm import get_llm


def check_llm() -> bool:
    """Make one tiny LLM call via langchain-google-genai and print the reply."""
    print("[1/2] Testing Gemini LLM connection...")
    try:
        llm = get_llm(request_timeout=30.0, max_retries=2, max_tokens=512)
    except ConfigError as exc:
        print(f"LLM check skipped/failed: {exc}")
        return False

    try:
        response = llm.invoke("Reply with exactly: OK")
        reply = response.text or response.content
        print(f"LLM model: {llm.model}")
        print(f"LLM reply: {reply}")
        return True
    except TimeoutError:
        print("LLM error: request timed out.")
        return False
    except Exception as exc:
        msg = str(exc).splitlines()[0][:240]
        print(f"LLM error ({type(exc).__name__}): {msg}")
        return False


def check_adzuna() -> bool:
    """Make one real Adzuna search and print status, count, and result fields."""
    print("\n[2/2] Testing Adzuna API connection...")
    try:
        cfg = load_adzuna_settings()
    except ConfigError as exc:
        print(f"Adzuna check skipped/failed: {exc}")
        return False

    country = "in"
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1"
    params = {
        "app_id": cfg.adzuna_app_id,
        "app_key": cfg.adzuna_app_key,
        "what": "data analyst",
        "where": "Bangalore",
        "results_per_page": 5,
    }

    try:
        response = httpx.get(url, params=params, timeout=15.0)
    except httpx.TimeoutException:
        print("Adzuna error: request timed out.")
        return False
    except httpx.RequestError as exc:
        print(f"Adzuna network error ({type(exc).__name__}): failed to reach api.adzuna.com.")
        return False

    print(f"HTTP status: {response.status_code}")
    if response.status_code != 200:
        snippet = response.text.strip().splitlines()[0][:200] if response.text else ""
        print(f"Adzuna error: non-200 response ({response.status_code}). {snippet}")
        return False

    try:
        data = response.json()
    except ValueError as exc:
        print(f"Adzuna error: invalid JSON response ({exc}).")
        return False

    results = data.get("results", [])
    print(f"Total count: {data.get('count')}")
    print(f"Returned results: {len(results)}")

    for idx, job in enumerate(results, start=1):
        company = (job.get("company") or {}).get("display_name")
        location = (job.get("location") or {}).get("display_name")
        print(
            f"  {idx}. title={job.get('title')!r} | "
            f"company={company!r} | "
            f"location={location!r} | "
            f"salary_min={job.get('salary_min')} | "
            f"salary_max={job.get('salary_max')} | "
            f"salary_is_predicted={job.get('salary_is_predicted')}"
        )

    if results:
        all_keys = sorted({k for job in results for k in job.keys()})
        print(f"Available job fields ({len(all_keys)}): {', '.join(all_keys)}")

    return True


def main() -> int:
    llm_ok = check_llm()
    adzuna_ok = check_adzuna()
    return 0 if (llm_ok and adzuna_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
