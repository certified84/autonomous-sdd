"""Shared fixtures.

Auto-isolates STATE_PATH per test so retry/blocklist helpers never touch the
real state.json.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator import pipeline as p


@pytest.fixture(autouse=True)
def isolated_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    state_file = tmp_path / "state.json"
    monkeypatch.setattr(p, "STATE_PATH", state_file)
    return state_file
