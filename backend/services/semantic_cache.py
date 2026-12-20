"""Redis-backed Semantic Cache for AuroraAgent (exact hash + BGE-M3 cosine similarity + KB invalidation)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from typing import Any, Optional

from dotenv import load_dotenv

from core.cache import cache as default_redis_cache
from rag.embedding import embedding_service as default_embedding_service

load_dotenv()

logger = logging.getLogger(__name__)

SEMANTIC_CACHE_ENABLED = os.getenv("SEMANTIC_CACHE_ENABLED", "true").strip().lower() != "false"
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.85"))
SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600"))
SEMANTIC_CACHE_MAX_ENTRIES = max(20, int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "200")))

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TRIM_RE = re.compile(r"[？?！!。.,，;；:：\s]+")

_VOLATILE_HINTS = (
    "天气",
    "气温",
    "下雨",
    "新闻",
    "头条",
    "热搜",
    "今天",
    "现在几点",
    "最新价格",
    "股价",
    "汇率",
    "weather",
    "headlines",
    "latest news",
    "breaking news",
)
_COREFERENCE_HINTS = (
    "它",
    "他们",
    "这个",
    "那个",
    "上面",
    "刚才",
    "前面",
    "继续",
    "展开说说",
    "为什么这么说",
    "it ",
    "that ",
    "above",
)


def normalize_query_text(query: str) -> str:
    lowered = (query or "").strip().lower()
    lowered = _WHITESPACE_RE.sub(" ", lowered)
    return _PUNCT_TRIM_RE.sub("", lowered)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class SemanticCacheService:
    """Two-tier Redis Semantic Cache (L1 exact normalized hash + L2 BGE-M3 cosine similarity).

    Partitioned per `kb_id` so Multi-KB isolation is never violated, with instant cache invalidation
    whenever documents in a KB are uploaded, updated, or deleted.
    """

    def __init__(
        self,
        *,
        redis_cache=None,
        embedding_service=None,
        enabled: Optional[bool] = None,
        similarity_threshold: Optional[float] = None,
        ttl_seconds: Optional[int] = None,
        max_entries_per_kb: Optional[int] = None,
    ):
        self._cache = redis_cache or default_redis_cache
        self._embedder = embedding_service or default_embedding_service
        self.enabled = SEMANTIC_CACHE_ENABLED if enabled is None else bool(enabled)
        self.similarity_threshold = (
            SEMANTIC_CACHE_THRESHOLD if similarity_threshold is None else float(similarity_threshold)
        )
        self.ttl_seconds = SEMANTIC_CACHE_TTL_SECONDS if ttl_seconds is None else int(ttl_seconds)
        self.max_entries_per_kb = (
            SEMANTIC_CACHE_MAX_ENTRIES if max_entries_per_kb is None else int(max_entries_per_kb)
        )

        self._lock = threading.RLock()
        self._stats = {
            "lookups": 0,
            "hits": 0,
            "exact_hits": 0,
            "semantic_hits": 0,
            "misses": 0,
            "stores": 0,
            "invalidations": 0,
            "saved_latency_ms": 0.0,
            "saved_tokens": 0,
        }

    @staticmethod
    def _stats_key() -> str:
        return "semcache:stats"

    def _record_stat(self, int_deltas: Optional[dict[str, int]] = None, float_deltas: Optional[dict[str, float]] = None) -> None:
        """Update both in-process counters and distributed Redis Hash stats (multi-worker consistent)."""
        with self._lock:
            for field, delta in (int_deltas or {}).items():
                self._stats[field] = int(self._stats.get(field, 0)) + int(delta)
            for field, delta in (float_deltas or {}).items():
                self._stats[field] = float(self._stats.get(field, 0.0)) + float(delta)

        if hasattr(self._cache, "hincrby"):
            for field, delta in (int_deltas or {}).items():
                if delta:
                    self._cache.hincrby(self._stats_key(), field, int(delta))
        if hasattr(self._cache, "hincrbyfloat"):
            for field, delta in (float_deltas or {}).items():
                if delta:
                    self._cache.hincrbyfloat(self._stats_key(), field, float(delta))

    @staticmethod
    def _entries_key(kb_id: str) -> str:
        return f"semcache:entries:{kb_id or 'default'}"

    @staticmethod
    def _exact_key(kb_id: str, query_hash: str) -> str:
        return f"semcache:exact:{kb_id or 'default'}:{query_hash}"

    @staticmethod
    def _query_hash(query: str) -> str:
        normalized = normalize_query_text(query)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]

    def is_query_eligible(
        self,
        query: str,
        *,
        has_attachments: bool = False,
        require_approval: bool = False,
        history_message_count: int = 0,
    ) -> bool:
        """Guard against caching volatile live queries, attachment turns, or ambiguous pronouns."""
        if not self.enabled:
            return False
        if has_attachments or require_approval:
            return False
        clean = (query or "").strip()
        if len(clean) < 4 or "http://" in clean.lower() or "https://" in clean.lower():
            return False
        lowered = clean.lower()
        if any(hint in lowered for hint in _VOLATILE_HINTS):
            return False
        if history_message_count > 0 and any(hint in lowered for hint in _COREFERENCE_HINTS):
            return False
        return True

    def is_response_eligible(self, rag_trace: Optional[dict], response_text: str) -> bool:
        """Only cache verified knowledge-base responses so unverified or live answers never poison cache."""
        if not self.enabled or not (response_text or "").strip():
            return False
        if not isinstance(rag_trace, dict):
            return False
        if rag_trace.get("cache_hit"):
            return False
        if rag_trace.get("route") != "knowledge_base":
            return False
        verification = rag_trace.get("verification")
        if isinstance(verification, dict) and verification.get("supported") is False:
            return False
        return True

    def _load_entries(self, kb_id: str) -> list[dict]:
        data = self._cache.get_json(self._entries_key(kb_id))
        if isinstance(data, list):
            now = time.time()
            return [e for e in data if float(e.get("expires_at", 0)) > now]
        return []

    def _save_entries(self, kb_id: str, entries: list[dict]) -> None:
        trimmed = entries[-self.max_entries_per_kb :]
        self._cache.set_json(self._entries_key(kb_id), trimmed, ttl=self.ttl_seconds)

    def lookup(
        self,
        query: str,
        *,
        kb_id: str = "default",
        has_attachments: bool = False,
        require_approval: bool = False,
        history_message_count: int = 0,
    ) -> Optional[dict[str, Any]]:
        """Lookup exact (L1) or BGE-M3 semantic (L2) match in Redis for the given `kb_id`."""
        if not self.is_query_eligible(
            query,
            has_attachments=has_attachments,
            require_approval=require_approval,
            history_message_count=history_message_count,
        ):
            return None

        t0 = time.perf_counter()
        resolved_kb = (kb_id or "default").strip() or "default"
        q_hash = self._query_hash(query)

        self._record_stat({"lookups": 1})

        # L1: Sub-millisecond exact normalized hash match (zero embedding cost!)
        exact = self._cache.get_json(self._exact_key(resolved_kb, q_hash))
        if isinstance(exact, dict) and exact.get("response"):
            lookup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            saved_ms = max(0.0, float(exact.get("original_latency_ms", 0.0)) - lookup_ms)
            saved_toks = int(exact.get("original_tokens", 0) or 0)
            self._record_stat(
                {"hits": 1, "exact_hits": 1, "saved_tokens": saved_toks},
                {"saved_latency_ms": saved_ms},
            )
            return {
                "response": exact["response"],
                "rag_trace": exact.get("rag_trace") or {},
                "match_type": "exact",
                "similarity": 1.0,
                "matched_query": exact.get("query", ""),
                "lookup_ms": lookup_ms,
                "original_latency_ms": float(exact.get("original_latency_ms", 0.0)),
                "original_tokens": saved_toks,
            }

        # L2: Dense vector cosine similarity match over Redis-stored entries for this kb_id
        entries = self._load_entries(resolved_kb)
        if not entries:
            self._record_stat({"misses": 1})
            return None

        try:
            query_vec = self._embedder.get_embeddings([query])[0]
        except Exception as exc:
            logger.debug("Semantic cache embedding skipped: %s", exc)
            self._record_stat({"misses": 1})
            return None

        best_entry = None
        best_sim = -1.0
        for entry in entries:
            emb = entry.get("embedding")
            if not isinstance(emb, list):
                continue
            sim = _cosine_similarity(query_vec, emb)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        lookup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if best_entry is not None and best_sim >= self.similarity_threshold:
            saved_ms = max(0.0, float(best_entry.get("original_latency_ms", 0.0)) - lookup_ms)
            saved_toks = int(best_entry.get("original_tokens", 0) or 0)
            self._record_stat(
                {"hits": 1, "semantic_hits": 1, "saved_tokens": saved_toks},
                {"saved_latency_ms": saved_ms},
            )
            return {
                "response": best_entry["response"],
                "rag_trace": best_entry.get("rag_trace") or {},
                "match_type": "semantic",
                "similarity": round(float(best_sim), 4),
                "matched_query": best_entry.get("query", ""),
                "lookup_ms": lookup_ms,
                "original_latency_ms": float(best_entry.get("original_latency_ms", 0.0)),
                "original_tokens": saved_toks,
            }

        self._record_stat({"misses": 1})
        return None

    def store(
        self,
        query: str,
        response: str,
        rag_trace: Optional[dict],
        *,
        kb_id: str = "default",
        original_latency_ms: float = 0.0,
        original_tokens: int = 0,
    ) -> bool:
        """Persist a verified response + query embedding into the KB's semantic cache namespace."""
        if not self.is_response_eligible(rag_trace, response):
            return False

        resolved_kb = (kb_id or "default").strip() or "default"
        q_hash = self._query_hash(query)
        try:
            embedding = [round(float(x), 6) for x in self._embedder.get_embeddings([query])[0]]
        except Exception as exc:
            logger.debug("Semantic cache store skipped (embed failed): %s", exc)
            return False

        # Keep clean serializable copy of rag_trace without bloated duplicated blobs
        clean_trace = json.loads(json.dumps(rag_trace or {}, ensure_ascii=False, default=str))
        now = time.time()
        expires_at = now + self.ttl_seconds

        exact_payload = {
            "query": query,
            "query_hash": q_hash,
            "response": response,
            "rag_trace": clean_trace,
            "original_latency_ms": round(float(original_latency_ms), 2),
            "original_tokens": int(original_tokens or 0),
            "cached_at": now,
            "expires_at": expires_at,
        }
        self._cache.set_json(self._exact_key(resolved_kb, q_hash), exact_payload, ttl=self.ttl_seconds)

        with self._lock:
            entries = [e for e in self._load_entries(resolved_kb) if e.get("query_hash") != q_hash]
            entries.append({**exact_payload, "embedding": embedding})
            self._save_entries(resolved_kb, entries)
        self._record_stat({"stores": 1})
        return True

    def invalidate_kb(self, kb_id: str = "default") -> None:
        """Immediately purge all exact & semantic cache entries for `kb_id` on document mutation."""
        resolved_kb = (kb_id or "default").strip() or "default"
        with self._lock:
            self._cache.delete(self._entries_key(resolved_kb))
            if hasattr(self._cache, "delete_pattern"):
                self._cache.delete_pattern(f"semcache:exact:{resolved_kb}:*")
        self._record_stat({"invalidations": 1})

    def invalidate_all(self) -> None:
        with self._lock:
            if hasattr(self._cache, "delete_pattern"):
                self._cache.delete_pattern("semcache:entries:*")
                self._cache.delete_pattern("semcache:exact:*")
        self._record_stat({"invalidations": 1})

    def get_stats(self) -> dict[str, Any]:
        distributed = self._cache.hgetall(self._stats_key()) if hasattr(self._cache, "hgetall") else None
        if isinstance(distributed, dict) and distributed:
            lookups = int(distributed.get("lookups", 0))
            hits = int(distributed.get("hits", 0))
            exact_hits = int(distributed.get("exact_hits", 0))
            semantic_hits = int(distributed.get("semantic_hits", 0))
            misses = int(distributed.get("misses", 0))
            stores = int(distributed.get("stores", 0))
            invalidations = int(distributed.get("invalidations", 0))
            saved_latency_ms = round(float(distributed.get("saved_latency_ms", 0.0)), 2)
            saved_tokens = int(distributed.get("saved_tokens", 0))
            stats_source = "redis"
        else:
            with self._lock:
                lookups = int(self._stats["lookups"])
                hits = int(self._stats["hits"])
                exact_hits = int(self._stats["exact_hits"])
                semantic_hits = int(self._stats["semantic_hits"])
                misses = int(self._stats["misses"])
                stores = int(self._stats["stores"])
                invalidations = int(self._stats["invalidations"])
                saved_latency_ms = round(float(self._stats["saved_latency_ms"]), 2)
                saved_tokens = int(self._stats["saved_tokens"])
                stats_source = "memory"

        return {
            "enabled": self.enabled,
            "stats_source": stats_source,
            "similarity_threshold": self.similarity_threshold,
            "ttl_seconds": self.ttl_seconds,
            "lookups": lookups,
            "hits": hits,
            "exact_hits": exact_hits,
            "semantic_hits": semantic_hits,
            "misses": misses,
            "hit_rate": round(hits / lookups, 4) if lookups > 0 else 0.0,
            "stores": stores,
            "invalidations": invalidations,
            "saved_latency_ms": saved_latency_ms,
            "saved_tokens": saved_tokens,
        }


semantic_cache = SemanticCacheService()
