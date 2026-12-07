"""Test fixtures: each test gets its own temporary SQLite database."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import settings  # noqa: E402


@pytest.fixture(scope="session")
def detector():
    from core.detector import Detector
    return Detector()  # fits the model on first use if the repository was freshly cloned


@pytest.fixture
def db_file(tmp_path, monkeypatch):
    path = tmp_path / "cases.sqlite3"
    monkeypatch.setattr(settings, "DATABASE_FILE", path)
    monkeypatch.setenv("SCAMSENSE_DB", str(path))
    return path


@pytest.fixture
def agent(db_file, detector):
    from core.agent import ScamSenseAgent
    return ScamSenseAgent(db_path=db_file, detector=detector)
