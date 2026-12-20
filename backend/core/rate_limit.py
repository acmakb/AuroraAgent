"""Distributed Redis ZSET sliding-window rate limiter with thread-safe in-memory fallback."""

from __future__ import annotations

from collections import deque
import os
import threading
import time
from typing import Optional
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import HTTPException, Request

from core.cache import cache as default_redis_cache

load_dotenv()

RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() != "false"
RATE_LIMIT_AUTH_PER_MIN = int(os.getenv("RATE_LIMIT_AUTH_PER_MIN", "20"))
RATE_LIMIT_CHAT_PER_MIN = int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "30"))


def extract_client_ip(request: Optional[Request]) -> str:
    if request is None:
        return "unknown"
    forwarded = (request.headers.get("x-forwarded-for") or "").strip()
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    client = getattr(request, "client", None)
    return str(getattr(client, "host", "") or "unknown")


class SlidingWindowRateLimiter:
    """Sliding-window rate limiter backed by Redis ZSET (multi-worker safe) with local fallback."""

    def __init__(self, *, redis_cache=None, enabled: Optional[bool] = None):
        self._cache = redis_cache or default_redis_cache
        self._enabled_override = enabled
        self._lock = threading.Lock()
        self._local_windows: dict[str, deque[int]] = {}

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return os.getenv("RATE_LIMIT_ENABLED", str(RATE_LIMIT_ENABLED)).strip().lower() != "false"

    def reset_local(self) -> None:
        with self._lock:
            self._local_windows.clear()

    def check(
        self,
        *,
        scope: str,
        identifier: str,
        limit: int,
        window_seconds: int = 60,
    ) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        if not self.enabled or limit <= 0 or window_seconds <= 0:
            return True, max(0, limit), 0

        safe_id = (identifier or "anonymous").strip()[:128]
        redis_key = f"ratelimit:{scope}:{safe_id}"
        now_ms = int(time.time() * 1000)

        # Prefer distributed Redis ZSET sliding window across multiple uvicorn workers
        if hasattr(self._cache, "sliding_window_hit"):
            distributed = self._cache.sliding_window_hit(
                redis_key,
                limit=limit,
                window_seconds=window_seconds,
                now_ms=now_ms,
                member=f"{now_ms}:{uuid4().hex[:8]}",
            )
            if distributed is not None:
                return distributed

        # Thread-safe in-memory sliding window fallback (single-node / offline tests)
        cutoff_ms = now_ms - window_seconds * 1000
        with self._lock:
            bucket = self._local_windows.setdefault(redis_key, deque())
            while bucket and bucket[0] <= cutoff_ms:
                bucket.popleft()
            if len(bucket) >= limit:
                oldest_ms = bucket[0]
                retry_after = max(1, int((oldest_ms + window_seconds * 1000 - now_ms + 999) // 1000))
                return False, 0, retry_after
            bucket.append(now_ms)
            return True, max(0, limit - len(bucket)), 0

    def enforce(
        self,
        *,
        scope: str,
        identifier: str,
        limit: int,
        window_seconds: int = 60,
        detail: str = "请求过于频繁，请稍后再试",
    ) -> None:
        allowed, _remaining, retry_after = self.check(
            scope=scope,
            identifier=identifier,
            limit=limit,
            window_seconds=window_seconds,
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"{detail}（请在 {retry_after} 秒后重试）",
                headers={"Retry-After": str(retry_after)},
            )


rate_limiter = SlidingWindowRateLimiter()
