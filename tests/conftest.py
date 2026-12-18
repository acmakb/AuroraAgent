"""Shared fixtures for AuroraAgent P0 concurrency, persistence, and security test suite."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


class FakeCache:
    """In-memory stand-in for RedisCache to test Cache-Aside behavior deterministically."""

    def __init__(self):
        self.store: dict[str, object] = {}

    def get_json(self, key: str):
        value = self.store.get(key)
        return copy.deepcopy(value) if value is not None else None

    def set_json(self, key: str, value, ttl=None) -> None:
        self.store[key] = copy.deepcopy(value)

    def delete(self, key: str) -> None:
        self.store.pop(key, None)

    def clear(self) -> None:
        self.store.clear()


@pytest.fixture()
def isolated_db(monkeypatch, tmp_path):
    """Provide an isolated per-test SQLite database with real per-thread connections."""
    import agent as agent_module
    import database as database_module
    import models  # noqa: F401

    db_file = tmp_path / "aurora_test.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=NullPool,
    )
    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    database_module.Base.metadata.create_all(bind=engine)

    fake_cache = FakeCache()
    monkeypatch.setattr(database_module, "engine", engine)
    monkeypatch.setattr(database_module, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(agent_module, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(agent_module, "cache", fake_cache)

    yield {
        "engine": engine,
        "SessionLocal": TestingSessionLocal,
        "cache": fake_cache,
        "storage": agent_module.ConversationStorage(),
    }

    engine.dispose()
