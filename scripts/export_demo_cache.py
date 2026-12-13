"""Export sanitized Adzuna cache entries needed by samples/*/run_notes.md into demo_cache/adzuna."""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.tools.jobs_api import CACHE_DIR, DEMO_CACHE_DIR, _cache_key  # noqa: E402

_SEARCH_CALL_RE = re.compile(r"search_jobs\(([^)]+)\)")
_CREDENTIAL_KEY_NAMES = ("app_id", "app_key", "api_key", "access_code", "google_api_key")
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
_QUERY_CREDENTIAL_RE = re.compile(r"(?:^|[?&])(app_id|app_key|api_key)=", re.IGNORECASE)


def _extract_sample_queries(samples_dir: Path) -> list[dict[str, Any]]:
    """Parse unique search_jobs(...) parameter dicts from samples/*/run_notes.md."""
    queries: list[dict[str, Any]] = []
    seen_digests: set[str] = set()

    for notes_path in sorted(samples_dir.glob("*/run_notes.md")):
        text = notes_path.read_text(encoding="utf-8")
        for line in text.splitlines():
            match = _SEARCH_CALL_RE.search(line)
            if not match:
                continue
            call_ast = ast.parse(f"f({match.group(1)})", mode="eval").body
            if not isinstance(call_ast, ast.Call):
                continue
            kwargs: dict[str, Any] = {}
            for kw in call_ast.keywords:
                if kw.arg:
                    kwargs[kw.arg] = ast.literal_eval(kw.value)
            if not {"what", "where", "country", "page", "results_per_page"}.issubset(kwargs):
                continue
            kwargs.setdefault("max_days_old", 30)
            digest = _cache_key(
                country=str(kwargs["country"]),
                what=str(kwargs["what"]),
                where=str(kwargs["where"]),
                max_days_old=int(kwargs["max_days_old"]),
                page=int(kwargs["page"]),
                results_per_page=int(kwargs["results_per_page"]),
            )
            if digest not in seen_digests:
                seen_digests.add(digest)
                kwargs["_digest"] = digest
                try:
                    kwargs["_source"] = str(notes_path.resolve().relative_to(PROJECT_ROOT))
                except ValueError:
                    kwargs["_source"] = str(notes_path)
                queries.append(kwargs)
    return queries


def _sanitize_redirect_urls(obj: Any, secret_values: list[str]) -> Any:
    """Strip any tracking query parameter (e.g. Adzuna's utm_source=app_id) matching an env value."""
    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "redirect_url" and isinstance(v, str):
                parsed = urlparse(v)
                pairs = [
                    (pk, pv)
                    for pk, pv in parse_qsl(parsed.query, keep_blank_values=True)
                    if not (
                        pk.lower() in {"utm_source", "app_id", "app_key", "api_key"}
                        or any(s and s in pv for s in secret_values)
                    )
                ]
                sanitized[k] = urlunparse(parsed._replace(query=urlencode(pairs)))
            else:
                sanitized[k] = _sanitize_redirect_urls(v, secret_values)
        return sanitized
    if isinstance(obj, list):
        return [_sanitize_redirect_urls(item, secret_values) for item in obj]
    return obj


def _scan_for_secrets(obj: Any, secret_values: list[str], path: str = "$") -> list[str]:
    """Return a list of violation descriptions if any credential key or secret value appears."""
    violations: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_str = str(k)
            k_lower = k_str.lower()
            if any(cred in k_lower for cred in _CREDENTIAL_KEY_NAMES):
                violations.append(f"credential key {k_str!r} at {path}")
            violations.extend(_scan_for_secrets(v, secret_values, f"{path}.{k_str}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            violations.extend(_scan_for_secrets(item, secret_values, f"{path}[{idx}]"))
    elif isinstance(obj, str):
        for secret in secret_values:
            if secret and secret in obj:
                violations.append(f"configured secret value at {path}")
        if _GOOGLE_KEY_RE.search(obj):
            violations.append(f"Google API key pattern at {path}")
        if _QUERY_CREDENTIAL_RE.search(obj):
            violations.append(f"URL credential parameter at {path}")
    return violations


def export_demo_cache(
    *,
    samples_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    target_cache_dir: Path | None = None,
) -> tuple[int, list[str]]:
    """Copy verified sample cache files from .cache/adzuna into demo_cache/adzuna."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    secret_values = [
        os.getenv(k, "").strip()
        for k in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "LIVE_ACCESS_CODE")
        if os.getenv(k, "").strip()
    ]

    s_dir = samples_dir or (PROJECT_ROOT / "samples")
    src_dir = source_cache_dir or CACHE_DIR
    dst_dir = target_cache_dir or DEMO_CACHE_DIR

    queries = _extract_sample_queries(s_dir)
    if not queries:
        raise RuntimeError(f"No search_jobs queries found in {s_dir}/*/run_notes.md")

    dst_dir.mkdir(parents=True, exist_ok=True)
    exported_files: list[str] = []

    for q in queries:
        digest = q["_digest"]
        src_file = src_dir / f"{digest}.json"
        if not src_file.is_file():
            raise FileNotFoundError(
                f"Missing source cache entry for {q['what']!r} ({q['where']!r}, page={q['page']}): {src_file}"
            )
        blob = json.loads(src_file.read_text(encoding="utf-8"))
        blob = _sanitize_redirect_urls(blob, secret_values)
        violations = _scan_for_secrets(blob, secret_values)
        if violations:
            raise ValueError(f"Credential check failed for {src_file.name}: {'; '.join(violations)}")

        dst_file = dst_dir / f"{digest}.json"
        dst_file.write_text(json.dumps(blob, indent=2), encoding="utf-8")
        exported_files.append(dst_file.name)

    return len(exported_files), exported_files


def main() -> int:
    count, files = export_demo_cache()
    print(f"Exported {count} verified demo cache entries to {DEMO_CACHE_DIR.relative_to(PROJECT_ROOT)}:")
    for name in files:
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
