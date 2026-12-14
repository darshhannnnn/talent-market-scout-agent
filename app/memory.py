"""Long-term user preference Store (LangGraph InMemoryStore + atomic JSON snapshot)."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

DEFAULT_USER_ID: str = "local"
PREFERENCES_NAMESPACE_PREFIX: str = "preferences"
ALLOWED_PREFERENCE_KEYS: tuple[str, ...] = ("currency", "default_country")

PREFERENCES_PATH: Path = (
    Path(__file__).resolve().parent.parent / ".memory" / "preferences.json"
)

_CURRENCY_RE = re.compile(r"^[A-Za-z]{3}$")
_COUNTRY_RE = re.compile(r"^[A-Za-z]{2}$")

_STORE_LOCK = threading.Lock()
_STORE: InMemoryStore | None = None
_SNAPSHOT_WARNING: str | None = None


def preferences_namespace(user_id: str | None = None) -> tuple[str, str]:
    """Return the Store namespace tuple for a user's preferences."""
    uid = (user_id or DEFAULT_USER_ID).strip() or DEFAULT_USER_ID
    return (PREFERENCES_NAMESPACE_PREFIX, uid)


def normalize_currency(value: Any) -> str | None:
    """Validate and normalize an ISO currency code (e.g. 'usd' -> 'USD')."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().upper()
    if not _CURRENCY_RE.match(cleaned):
        return None
    return cleaned


def normalize_country(value: Any) -> str | None:
    """Validate and normalize an Adzuna two-letter country code (mapping 'uk' -> 'gb')."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    if cleaned == "uk":
        cleaned = "gb"
    if not _COUNTRY_RE.match(cleaned):
        return None
    return cleaned


def _extract_item_value(item: Any, key: str) -> str | None:
    """Extract and validate a preference value from a LangGraph Store Item."""
    if item is None:
        return None
    raw_val = getattr(item, "value", None)
    if not isinstance(raw_val, dict):
        return None
    candidate = raw_val.get("value", raw_val.get(key))
    if key == "currency":
        return normalize_currency(candidate)
    if key == "default_country":
        return normalize_country(candidate)
    return None


def _build_snapshot_payload(store: BaseStore) -> dict[str, dict[str, dict[str, str]]]:
    """Serialize ONLY the preferences namespace and ONLY the two allowed keys."""
    users: dict[str, dict[str, str]] = {}
    for item in store.search((PREFERENCES_NAMESPACE_PREFIX,)):
        ns = getattr(item, "namespace", ())
        key = getattr(item, "key", "")
        if (
            not isinstance(ns, tuple)
            or len(ns) != 2
            or ns[0] != PREFERENCES_NAMESPACE_PREFIX
            or key not in ALLOWED_PREFERENCE_KEYS
        ):
            continue
        user_id = str(ns[1]).strip() or DEFAULT_USER_ID
        val = _extract_item_value(item, key)
        if val is None:
            continue
        users.setdefault(user_id, {})[key] = val
    return {PREFERENCES_NAMESPACE_PREFIX: users}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via a temp file in the same directory and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_snapshot_into_store(
    store: BaseStore,
    snapshot_path: Path | None = None,
) -> list[str]:
    """Load persisted preferences JSON into `store`, ignoring corrupt data without crashing."""
    target = snapshot_path or PREFERENCES_PATH
    warnings: list[str] = []
    if not target.exists():
        return warnings

    try:
        raw_text = target.read_text(encoding="utf-8")
        if not raw_text.strip():
            return warnings
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        warnings.append(
            f"memory snapshot corrupt ({type(exc).__name__}); started with empty preferences"
        )
        return warnings

    if not isinstance(data, dict):
        warnings.append("memory snapshot invalid root structure; started with empty preferences")
        return warnings

    prefs_by_user = data.get(PREFERENCES_NAMESPACE_PREFIX)
    if prefs_by_user is None:
        warnings.append("memory snapshot missing preferences namespace; started empty")
        return warnings
    if not isinstance(prefs_by_user, dict):
        warnings.append("memory snapshot preferences section invalid; started empty")
        return warnings

    ignored_extra = False
    for user_id, entries in prefs_by_user.items():
        if not isinstance(user_id, str) or not isinstance(entries, dict):
            ignored_extra = True
            continue
        ns = preferences_namespace(user_id)
        for key, raw_val in entries.items():
            if key not in ALLOWED_PREFERENCE_KEYS:
                ignored_extra = True
                continue
            normalized = (
                normalize_currency(raw_val)
                if key == "currency"
                else normalize_country(raw_val)
            )
            if normalized is None:
                ignored_extra = True
                continue
            store.put(ns, key, {"value": normalized})

    if ignored_extra:
        warnings.append("memory snapshot contained invalid or disallowed keys; ignored them")
    return warnings


def create_store_from_snapshot(
    snapshot_path: Path | None = None,
) -> tuple[InMemoryStore, list[str]]:
    """Create a fresh InMemoryStore populated from the JSON snapshot file."""
    store = InMemoryStore()
    warnings = load_snapshot_into_store(store, snapshot_path=snapshot_path)
    return store, warnings


def get_store() -> InMemoryStore:
    """Return the shared process-level InMemoryStore, hydrating from disk on first access."""
    global _STORE, _SNAPSHOT_WARNING
    with _STORE_LOCK:
        if _STORE is None:
            store, warnings = create_store_from_snapshot(PREFERENCES_PATH)
            _STORE = store
            _SNAPSHOT_WARNING = "; ".join(warnings) if warnings else None
        return _STORE


def reset_store(
    *,
    load_snapshot: bool = True,
    snapshot_path: Path | None = None,
) -> tuple[InMemoryStore, list[str]]:
    """Reset the shared InMemoryStore (used on startup simulation or test isolation)."""
    global _STORE, _SNAPSHOT_WARNING
    with _STORE_LOCK:
        target = snapshot_path or PREFERENCES_PATH
        if load_snapshot:
            store, warnings = create_store_from_snapshot(target)
        else:
            store = InMemoryStore()
            warnings = []
        _STORE = store
        _SNAPSHOT_WARNING = "; ".join(warnings) if warnings else None
        return store, warnings


def consume_snapshot_warning() -> str | None:
    """Return and clear any pending snapshot-corruption warning for run_notes."""
    global _SNAPSHOT_WARNING
    with _STORE_LOCK:
        warn = _SNAPSHOT_WARNING
        _SNAPSHOT_WARNING = None
        return warn


def peek_snapshot_warning() -> str | None:
    """Return any recorded snapshot-corruption warning without clearing it."""
    with _STORE_LOCK:
        return _SNAPSHOT_WARNING


def load_preferences_from_store(
    store: BaseStore | None,
    user_id: str = DEFAULT_USER_ID,
) -> dict[str, str]:
    """Read remembered currency and default_country for `user_id` from `store`."""
    if store is None:
        return {}
    ns = preferences_namespace(user_id)
    prefs: dict[str, str] = {}
    for key in ALLOWED_PREFERENCE_KEYS:
        item = store.get(ns, key)
        val = _extract_item_value(item, key)
        if val is not None:
            prefs[key] = val
    return prefs


def save_preferences_to_store(
    store: BaseStore | None,
    *,
    user_id: str = DEFAULT_USER_ID,
    currency: str | None = None,
    default_country: str | None = None,
    snapshot_path: Path | None = None,
) -> dict[str, str]:
    """Write explicit preference keys into `store` and atomically rewrite the snapshot."""
    if store is None:
        return {}
    ns = preferences_namespace(user_id)
    saved: dict[str, str] = {}

    if currency is not None:
        norm_cur = normalize_currency(currency)
        if norm_cur is not None:
            store.put(ns, "currency", {"value": norm_cur})
            saved["currency"] = norm_cur

    if default_country is not None:
        norm_country = normalize_country(default_country)
        if norm_country is not None:
            store.put(ns, "default_country", {"value": norm_country})
            saved["default_country"] = norm_country

    if saved:
        target = snapshot_path or PREFERENCES_PATH
        payload = _build_snapshot_payload(store)
        _atomic_write_json(target, payload)
    return saved


def forget_preferences(
    store: BaseStore | None = None,
    *,
    user_id: str = DEFAULT_USER_ID,
    snapshot_path: Path | None = None,
) -> bool:
    """Delete remembered preferences for `user_id` from `store` and remove/update snapshot."""
    target_store = store if store is not None else get_store()
    ns = preferences_namespace(user_id)
    removed = False

    existing_items = list(target_store.search(ns))
    for item in existing_items:
        target_store.delete(ns, item.key)
        removed = True
    for key in ALLOWED_PREFERENCE_KEYS:
        if target_store.get(ns, key) is not None:
            target_store.delete(ns, key)
            removed = True

    target = snapshot_path or PREFERENCES_PATH
    remaining_payload = _build_snapshot_payload(target_store)
    if remaining_payload.get(PREFERENCES_NAMESPACE_PREFIX):
        _atomic_write_json(target, remaining_payload)
    else:
        if target.exists():
            target.unlink(missing_ok=True)
            removed = True

    return removed
