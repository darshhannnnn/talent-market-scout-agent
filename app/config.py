"""Configuration loader for Talent Market Scout."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

MIN_POSTINGS: int = 30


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
