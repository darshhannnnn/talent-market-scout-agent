"""Ensure project root is importable and isolate persistent preference memory in tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.memory as app_memory


@pytest.fixture(autouse=True)
def _isolate_memory_store(monkeypatch, tmp_path):
    """Keep tests isolated from any developer .memory/preferences.json on disk."""
    snap_path = tmp_path / ".memory" / "preferences.json"
    monkeypatch.setattr(app_memory, "PREFERENCES_PATH", snap_path)
    app_memory.reset_store(load_snapshot=False, snapshot_path=snap_path)
    yield
    app_memory.reset_store(load_snapshot=False, snapshot_path=snap_path)
