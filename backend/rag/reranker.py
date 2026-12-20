"""Pluggable multi-engine Cross-Encoder Reranker (Jina HTTP API + local Sentence-Transformers)."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import requests

load_dotenv()

logger = logging.getLogger(__name__)

RERANK_PROVIDER = os.getenv("RERANK_PROVIDER", "auto").strip().lower()
RERANK_MODEL = os.getenv("RERANK_MODEL", "").strip()
RERANK_BINDING_HOST = os.getenv("RERANK_BINDING_HOST", "").strip()
RERANK_API_KEY = os.getenv("RERANK_API_KEY", "").strip()

LOCAL_RERANK_MODEL = (
    os.getenv("LOCAL_RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1").strip()
    or "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
LOCAL_RERANK_DEVICE = os.getenv("LOCAL_RERANK_DEVICE", os.getenv("EMBEDDING_DEVICE", "cpu")).strip() or "cpu"


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _format_rerank_endpoint(binding_host: str) -> str:
    if not binding_host:
        return ""
    host = binding_host.strip().rstrip("/")
    return host if host.endswith("/v1/rerank") else f"{host}/v1/rerank"


def _build_rerank_passage(doc: dict) -> str:
    text = str(doc.get("text") or "").strip()
    prefix = str(doc.get("context_prefix") or "").strip()
    if prefix and not text.startswith(prefix):
        return f"{prefix}\n{text}"
    return text


class RerankService:
    """Thread-safe multi-engine reranker with graceful auto-selection and degradation."""

    def __init__(self):
        self._local_models: dict[tuple[str, str], Any] = {}
        self._local_lock = threading.Lock()

    def _has_jina_config(self) -> bool:
        return bool(RERANK_MODEL and RERANK_API_KEY and RERANK_BINDING_HOST)

    def resolve_provider(self, override_provider: Optional[str] = None) -> str:
        provider = (override_provider or RERANK_PROVIDER or "auto").strip().lower()
        if provider in {"none", "off", "disabled", "false"}:
            return "none"
        if provider == "jina":
            return "jina" if self._has_jina_config() else "none"
        if provider == "local":
            return "local"
        # auto: prefer configured external Jina API, otherwise local multilingual CrossEncoder
        return "jina" if self._has_jina_config() else "local"

    def _get_local_cross_encoder(self, model_name: str, device: str):
        key = (model_name, device)
        model = self._local_models.get(key)
        if model is not None:
            return model
        with self._local_lock:
            model = self._local_models.get(key)
            if model is not None:
                return model
            from sentence_transformers import CrossEncoder

            try:
                model = CrossEncoder(model_name, device=device, local_files_only=True)
            except Exception:
                model = CrossEncoder(model_name, device=device)
            self._local_models[key] = model
            return model

    def _rerank_with_jina(
        self,
        query: str,
        docs: List[dict],
        top_k: int,
    ) -> Tuple[List[dict], Dict[str, Any]]:
        endpoint = _format_rerank_endpoint(RERANK_BINDING_HOST)
        meta: Dict[str, Any] = {
            "rerank_enabled": True,
            "rerank_applied": True,
            "rerank_provider": "jina",
            "rerank_model": RERANK_MODEL,
            "rerank_endpoint": endpoint,
            "rerank_error": None,
            "candidate_count": len(docs),
        }
        payload = {
            "model": RERANK_MODEL,
            "query": query,
            "documents": [_build_rerank_passage(doc) for doc in docs],
            "top_n": min(top_k, len(docs)),
            "return_documents": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {RERANK_API_KEY}",
        }
        t0 = time.perf_counter()
        try:
            response = requests.post(endpoint, headers=headers, json=payload, timeout=15)
            meta["rerank_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            if response.status_code >= 400:
                meta["rerank_error"] = f"HTTP {response.status_code}: {response.text[:300]}"
                return docs[:top_k], meta

            items = response.json().get("results", [])
            reranked = []
            for item in items:
                idx = item.get("index")
                if isinstance(idx, int) and 0 <= idx < len(docs):
                    doc = dict(docs[idx])
                    score = item.get("relevance_score")
                    if score is not None:
                        doc["rerank_score"] = float(score)
                    reranked.append(doc)

            if reranked:
                reranked.sort(key=lambda d: float(d.get("rerank_score", 0.0)), reverse=True)
                return reranked[:top_k], meta

            meta["rerank_error"] = "empty_rerank_results"
            return docs[:top_k], meta
        except (requests.RequestException, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            meta["rerank_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            meta["rerank_error"] = str(exc)
            return docs[:top_k], meta

    def _rerank_with_local(
        self,
        query: str,
        docs: List[dict],
        top_k: int,
    ) -> Tuple[List[dict], Dict[str, Any]]:
        meta: Dict[str, Any] = {
            "rerank_enabled": True,
            "rerank_applied": False,
            "rerank_provider": "local",
            "rerank_model": LOCAL_RERANK_MODEL,
            "rerank_endpoint": "local://sentence-transformers",
            "rerank_error": None,
            "candidate_count": len(docs),
        }
        t0 = time.perf_counter()
        try:
            cross_encoder = self._get_local_cross_encoder(LOCAL_RERANK_MODEL, LOCAL_RERANK_DEVICE)
            pairs = [(query, _build_rerank_passage(doc)) for doc in docs]
            raw_scores = cross_encoder.predict(pairs)
            meta["rerank_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            meta["rerank_applied"] = True

            reranked = []
            for doc, raw_score in zip(docs, raw_scores):
                item = dict(doc)
                # Normalize raw Cross-Encoder logit into (0, 1) via sigmoid for consistent display & thresholding.
                item["rerank_raw_score"] = float(raw_score)
                item["rerank_score"] = round(_sigmoid(float(raw_score)), 6)
                reranked.append(item)

            reranked.sort(
                key=lambda d: (float(d.get("rerank_score", 0.0)), float(d.get("score", 0.0))),
                reverse=True,
            )
            return reranked[:top_k], meta
        except Exception as exc:
            meta["rerank_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            meta["rerank_error"] = str(exc)
            logger.warning("Local Cross-Encoder rerank failed, falling back to initial order: %s", exc)
            return docs[:top_k], meta

    def rerank(
        self,
        query: str,
        docs: List[dict],
        top_k: int = 5,
        *,
        enabled: Optional[bool] = None,
        provider: Optional[str] = None,
    ) -> Tuple[List[dict], Dict[str, Any]]:
        """Rerank candidate passages against `query` using the active engine."""
        if not docs:
            resolved = self.resolve_provider(provider)
            return [], {
                "rerank_enabled": (resolved != "none") if enabled is None else bool(enabled),
                "rerank_applied": False,
                "rerank_provider": resolved,
                "rerank_model": RERANK_MODEL if resolved == "jina" else (LOCAL_RERANK_MODEL if resolved == "local" else None),
                "rerank_endpoint": _format_rerank_endpoint(RERANK_BINDING_HOST) if resolved == "jina" else ("local://sentence-transformers" if resolved == "local" else ""),
                "rerank_error": None,
                "candidate_count": 0,
                "rerank_latency_ms": 0.0,
            }

        resolved = "none" if enabled is False else self.resolve_provider(provider)
        if resolved == "none":
            return docs[:top_k], {
                "rerank_enabled": False,
                "rerank_applied": False,
                "rerank_provider": "none",
                "rerank_model": None,
                "rerank_endpoint": "",
                "rerank_error": None,
                "candidate_count": len(docs),
                "rerank_latency_ms": 0.0,
            }

        if resolved == "jina":
            reranked, meta = self._rerank_with_jina(query, docs, top_k)
            if meta.get("rerank_error") and (provider or RERANK_PROVIDER) == "auto":
                # Graceful auto fallback from failed external API to local Cross-Encoder
                local_docs, local_meta = self._rerank_with_local(query, docs, top_k)
                if local_meta.get("rerank_applied"):
                    local_meta["rerank_fallback_from"] = f"jina ({meta['rerank_error']})"
                    return local_docs, local_meta
            return reranked, meta

        return self._rerank_with_local(query, docs, top_k)


rerank_service = RerankService()
