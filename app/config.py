"""Configuration loader for Talent Market Scout."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

ADZUNA_DEFAULT_BASE_URL: str = "https://api.adzuna.com/v1/api/jobs"
MIN_POSTINGS: int = 30
BATCH_SIZE: int = 200


def get_adzuna_base_url() -> str:
    """Return Adzuna API base URL, allowing ADZUNA_BASE_URL override for local test servers."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    override = os.getenv("ADZUNA_BASE_URL", "").strip().rstrip("/")
    return override or ADZUNA_DEFAULT_BASE_URL

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "sg": "SGD",
}

SALARY_BOUNDS: dict[str, tuple[float, float]] = {
    "INR": (100_000.0, 50_000_000.0),
    "USD": (15_000.0, 1_000_000.0),
    "GBP": (10_000.0, 500_000.0),
    "CAD": (20_000.0, 1_200_000.0),
    "AUD": (25_000.0, 1_200_000.0),
    "EUR": (15_000.0, 800_000.0),
    "SGD": (20_000.0, 1_200_000.0),
}

CURRENCY_RATE_AS_OF: str = "2026-12-01"
CURRENCY_RATES_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0119,
    "GBP": 1.27,
    "EUR": 1.06,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
}


class ConfigError(ValueError):
    """Raised when required configuration or API keys are missing."""


class LLMSettings(BaseModel):
    """Configuration required for Google Gemini LLM calls."""

    google_api_key: str
    llm_model: str


class AdzunaSettings(BaseModel):
    """Configuration required for Adzuna Jobs API calls."""

    adzuna_app_id: str
    adzuna_app_key: str
    adzuna_default_country: str


class Settings(BaseModel):
    """Complete application settings."""

    google_api_key: str
    llm_model: str
    adzuna_app_id: str
    adzuna_app_key: str
    adzuna_default_country: str


def _require_env(keys: tuple[str, ...]) -> dict[str, str]:
    """Return non-empty values for required environment variables or raise ConfigError."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    values: dict[str, str] = {}
    missing: list[str] = []
    for key in keys:
        val = os.getenv(key, "").strip()
        if not val:
            missing.append(key)
        else:
            values[key] = val
    if missing:
        raise ConfigError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Set them in .env or the shell environment."
        )
    return values


def load_llm_settings() -> LLMSettings:
    """Load and validate LLM configuration from environment."""
    vals = _require_env(("GOOGLE_API_KEY", "LLM_MODEL"))
    return LLMSettings(
        google_api_key=vals["GOOGLE_API_KEY"],
        llm_model=vals["LLM_MODEL"],
    )


def load_adzuna_settings() -> AdzunaSettings:
    """Load and validate Adzuna configuration from environment."""
    vals = _require_env(("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "ADZUNA_DEFAULT_COUNTRY"))
    return AdzunaSettings(
        adzuna_app_id=vals["ADZUNA_APP_ID"],
        adzuna_app_key=vals["ADZUNA_APP_KEY"],
        adzuna_default_country=vals["ADZUNA_DEFAULT_COUNTRY"],
    )


def load_adzuna_cache_settings() -> tuple[bool, float]:
    """Return (cache_enabled, ttl_hours) from ADZUNA_CACHE and ADZUNA_CACHE_TTL_HOURS."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    raw_enabled = os.getenv("ADZUNA_CACHE", "true").strip().lower()
    enabled = raw_enabled not in {"0", "false", "no", "off"}

    raw_ttl = os.getenv("ADZUNA_CACHE_TTL_HOURS", "24").strip()
    try:
        ttl_hours = max(0.0, float(raw_ttl))
    except ValueError:
        ttl_hours = 24.0
    return enabled, ttl_hours


def is_hosted_demo() -> bool:
    """Return True when HOSTED_DEMO enables public-host access controls and seed-cache gating."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    raw = os.getenv("HOSTED_DEMO", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def get_live_access_code() -> str:
    """Return configured LIVE_ACCESS_CODE (empty string if unset)."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    return os.getenv("LIVE_ACCESS_CODE", "").strip()


def get_live_runs_per_day() -> int:
    """Return max daily hosted live runs from LIVE_RUNS_PER_DAY (default 10)."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    raw = os.getenv("LIVE_RUNS_PER_DAY", "10").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 10


def _load_max_parallel_batches() -> int:
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    raw = os.getenv("MAX_PARALLEL_BATCHES", "3").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 3


MAX_PARALLEL_BATCHES: int = _load_max_parallel_batches()


def get_max_parallel_batches() -> int:
    """Return max concurrent Send branches (respecting MAX_PARALLEL_BATCHES env or constant)."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    raw = os.getenv("MAX_PARALLEL_BATCHES")
    if raw is not None and raw.strip():
        try:
            return max(1, int(raw.strip()))
        except ValueError:
            return max(1, int(MAX_PARALLEL_BATCHES))
    return max(1, int(MAX_PARALLEL_BATCHES))


def is_fresh_adzuna_allowed() -> bool:
    """Return whether uncached fresh Adzuna API calls are allowed (always True locally)."""
    if not is_hosted_demo():
        return True
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    raw = os.getenv("ALLOW_FRESH_ADZUNA", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def is_memory_enabled() -> bool:
    """Return whether Store preference memory is enabled (True locally; False by default when HOSTED_DEMO=true)."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    raw = os.getenv("MEMORY_ENABLED", "").strip().lower()
    if is_hosted_demo():
        return raw in {"1", "true", "yes", "on"}
    if not raw:
        return True
    return raw not in {"0", "false", "no", "off"}


def load_settings() -> Settings:
    """Load and validate all required application settings."""
    vals = _require_env(
        (
            "GOOGLE_API_KEY",
            "ADZUNA_APP_ID",
            "ADZUNA_APP_KEY",
            "LLM_MODEL",
            "ADZUNA_DEFAULT_COUNTRY",
        )
    )
    return Settings(
        google_api_key=vals["GOOGLE_API_KEY"],
        llm_model=vals["LLM_MODEL"],
        adzuna_app_id=vals["ADZUNA_APP_ID"],
        adzuna_app_key=vals["ADZUNA_APP_KEY"],
        adzuna_default_country=vals["ADZUNA_DEFAULT_COUNTRY"],
    )
