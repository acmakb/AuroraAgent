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
        self.hashes: dict[str, dict[str, float | int]] = {}

    def ping(self) -> bool:
        return True

    def hincrby(self, key: str, field: str, amount: int = 1) -> int:
        bucket = self.hashes.setdefault(key, {})
        bucket[field] = int(bucket.get(field, 0)) + int(amount)
        return int(bucket[field])

    def hincrbyfloat(self, key: str, field: str, amount: float) -> float:
        bucket = self.hashes.setdefault(key, {})
        bucket[field] = float(bucket.get(field, 0.0)) + float(amount)
        return float(bucket[field])

    def hgetall(self, key: str) -> dict[str, str]:
        bucket = self.hashes.get(key) or {}
        return {k: str(v) for k, v in bucket.items()}

    def get_json(self, key: str):
        value = self.store.get(key)
        return copy.deepcopy(value) if value is not None else None

    def set_json(self, key: str, value, ttl=None) -> None:
        self.store[key] = copy.deepcopy(value)

    def delete(self, key: str) -> None:
        self.store.pop(key, None)

    def delete_pattern(self, pattern: str) -> None:
        import fnmatch

        to_remove = [k for k in self.store if fnmatch.fnmatch(k, pattern)]
        for k in to_remove:
            self.store.pop(k, None)

    def clear(self) -> None:
        self.store.clear()
        self.hashes.clear()


@pytest.fixture()
def isolated_db(monkeypatch, tmp_path):
    """Provide an isolated per-test SQLite database with real per-thread connections."""
    from agents import storage as storage_module
    from api import deps as api_deps
    from core import cache as cache_module
    from core import rate_limit as rate_limit_module
    from db import database as database_module
    from db import models  # noqa: F401
    from services import semantic_cache as semcache_module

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
    # Seed default KB in isolated test DB
    _db = TestingSessionLocal()
    _db.add(
        models.KnowledgeBase(
            kb_id="default",
            name="默认知识库",
            description="Test default KB",
            owner_username="system",
            is_public=True,
        )
    )
    _db.commit()
    _db.close()

    fake_cache = FakeCache()
    monkeypatch.setattr(database_module, "engine", engine)
    monkeypatch.setattr(database_module, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(cache_module, "cache", fake_cache)
    monkeypatch.setattr(semcache_module.semantic_cache, "_cache", fake_cache)
    monkeypatch.setattr(rate_limit_module.rate_limiter, "_cache", fake_cache)
    monkeypatch.setattr(api_deps, "redis_cache", fake_cache)
    monkeypatch.setattr(api_deps, "rate_limiter", rate_limit_module.rate_limiter)
    rate_limit_module.rate_limiter.reset_local()

    yield {
        "engine": engine,
        "SessionLocal": TestingSessionLocal,
        "cache": fake_cache,
        "storage": storage_module.ConversationStorage(),
    }

    engine.dispose()
