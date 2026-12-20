import json
import os
from typing import Any, Optional

import redis


class RedisCache:
    def __init__(self):
        self.redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.key_prefix = os.getenv("REDIS_KEY_PREFIX", "aurora")
        self.default_ttl = int(os.getenv("REDIS_CACHE_TTL_SECONDS", "300"))
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
        return self._client

    def ping(self) -> bool:
        try:
            return bool(self._get_client().ping())
        except Exception:
            return False

    def hincrby(self, key: str, field: str, amount: int = 1) -> Optional[int]:
        try:
            return int(self._get_client().hincrby(self._key(key), field, int(amount)))
        except Exception:
            return None

    def hincrbyfloat(self, key: str, field: str, amount: float) -> Optional[float]:
        try:
            return float(self._get_client().hincrbyfloat(self._key(key), field, float(amount)))
        except Exception:
            return None

    def hgetall(self, key: str) -> Optional[dict[str, str]]:
        try:
            data = self._get_client().hgetall(self._key(key))
            return dict(data) if isinstance(data, dict) else None
        except Exception:
            return None

    def sliding_window_hit(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: int,
        now_ms: int,
        member: str,
    ) -> Optional[tuple[bool, int, int]]:
        """Distributed Redis ZSET sliding-window check -> (allowed, remaining, retry_after_sec)."""
        try:
            client = self._get_client()
            full_key = self._key(key)
            cutoff_ms = now_ms - window_seconds * 1000
            pipe = client.pipeline()
            pipe.zremrangebyscore(full_key, 0, cutoff_ms)
            pipe.zcard(full_key)
            _, current_count = pipe.execute()
            current_count = int(current_count or 0)
            if current_count >= limit:
                oldest = client.zrange(full_key, 0, 0, withscores=True)
                if oldest:
                    oldest_ms = int(oldest[0][1])
                    retry_after = max(1, int((oldest_ms + window_seconds * 1000 - now_ms + 999) // 1000))
                else:
                    retry_after = max(1, window_seconds)
                return False, 0, retry_after

            pipe2 = client.pipeline()
            pipe2.zadd(full_key, {member: now_ms})
            pipe2.expire(full_key, window_seconds + 5)
            pipe2.execute()
            return True, max(0, limit - current_count - 1), 0
        except Exception:
            return None

    def _key(self, key: str) -> str:
        return f"{self.key_prefix}:{key}"

    def get_json(self, key: str) -> Optional[Any]:
        try:
            value = self._get_client().get(self._key(key))
            if not value:
                return None
            return json.loads(value)
        except Exception:
            return None

    def set_json(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        try:
            payload = json.dumps(value, ensure_ascii=False)
            self._get_client().setex(self._key(key), ttl or self.default_ttl, payload)
        except Exception:
            return

    def delete(self, key: str) -> None:
        try:
            self._get_client().delete(self._key(key))
        except Exception:
            return

    def delete_pattern(self, pattern: str) -> None:
        try:
            client = self._get_client()
            full_pattern = self._key(pattern)
            batch = []
            for key in client.scan_iter(match=full_pattern, count=200):
                batch.append(key)
                if len(batch) >= 200:
                    client.delete(*batch)
                    batch.clear()
            if batch:
                client.delete(*batch)
        except Exception:
            return


cache = RedisCache()
