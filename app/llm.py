"""LLM factory for Talent Market Scout."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import load_llm_settings


def get_llm(
    model: str | None = None,
    *,
    request_timeout: float = 30.0,
    max_retries: int = 2,
    max_tokens: int | None = None,
) -> ChatGoogleGenerativeAI:
    """Return a configured ChatGoogleGenerativeAI instance without ignored sampling args."""
    cfg = load_llm_settings()
    kwargs: dict[str, object] = {
        "model": model or cfg.llm_model,
        "api_key": cfg.google_api_key,
        "request_timeout": request_timeout,
        "max_retries": max_retries,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return ChatGoogleGenerativeAI(**kwargs)
