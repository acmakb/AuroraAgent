"""Full-pipeline Latency Waterfall, Token/Cost Accounting, and Observability Telemetry."""

from __future__ import annotations

from collections import Counter
import math
import os
import statistics
from typing import Any, Optional
from uuid import uuid4

from dotenv import load_dotenv

from db import database as database_module
from db.models import RequestTelemetry
from services.semantic_cache import semantic_cache

load_dotenv()

# Configurable per-1M-token pricing in CNY (defaults aligned with mainstream Ark/Doubao/DeepSeek tiers)
LLM_INPUT_COST_PER_1M_CNY = float(os.getenv("LLM_INPUT_COST_PER_1M_CNY", "0.8"))
LLM_OUTPUT_COST_PER_1M_CNY = float(os.getenv("LLM_OUTPUT_COST_PER_1M_CNY", "2.0"))


def estimate_tokens(text: str) -> int:
    """Heuristic token count fallback when an upstream provider omits usage_metadata."""
    raw = (text or "").strip()
    if not raw:
        return 0
    cjk = sum(1 for ch in raw if "\u4e00" <= ch <= "\u9fff")
    other = len(raw) - cjk
    return max(1, int(cjk * 1.15 + other * 0.35))


def calculate_cost_cny(input_tokens: int, output_tokens: int) -> float:
    cost = (
        max(0, int(input_tokens)) * LLM_INPUT_COST_PER_1M_CNY
        + max(0, int(output_tokens)) * LLM_OUTPUT_COST_PER_1M_CNY
    ) / 1_000_000.0
    return round(cost, 6)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def build_telemetry_payload(
    *,
    request_id: Optional[str] = None,
    kb_id: str = "default",
    route: str = "direct_chat",
    cache_hit: bool = False,
    cache_match_type: str = "miss",
    cache_similarity: Optional[float] = None,
    stage_timings_ms: Optional[dict[str, float]] = None,
    ttft_ms: Optional[float] = None,
    total_latency_ms: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    groundedness_score: Optional[float] = None,
    mcp_used: bool = False,
    hitl_triggered: bool = False,
) -> dict[str, Any]:
    total_tokens = max(0, int(input_tokens)) + max(0, int(output_tokens))
    cost = 0.0 if cache_hit else calculate_cost_cny(input_tokens, output_tokens)
    clean_stages = {
        str(k): round(float(v), 2)
        for k, v in (stage_timings_ms or {}).items()
        if v is not None and float(v) >= 0.0
    }
    return {
        "request_id": request_id or uuid4().hex[:16],
        "kb_id": kb_id or "default",
        "route": route or "direct_chat",
        "cache_hit": bool(cache_hit),
        "cache_match_type": cache_match_type or ("exact" if cache_hit else "miss"),
        "cache_similarity": round(float(cache_similarity), 4) if cache_similarity is not None else None,
        "mcp_used": bool(mcp_used),
        "hitl_triggered": bool(hitl_triggered),
        "groundedness_score": round(float(groundedness_score), 4) if groundedness_score is not None else None,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": total_tokens,
        "estimated_cost_cny": cost,
        "ttft_ms": round(float(ttft_ms), 2) if ttft_ms is not None else None,
        "total_latency_ms": round(float(total_latency_ms), 2),
        "stage_timings_ms": clean_stages,
    }


def record_request_telemetry(
    *,
    username: str,
    session_id: str,
    query_preview: str,
    telemetry: dict[str, Any],
) -> None:
    """Persist per-turn latency waterfall & token/cost record to PostgreSQL."""
    db = database_module.SessionLocal()
    try:
        row = RequestTelemetry(
            request_id=str(telemetry.get("request_id") or uuid4().hex[:16]),
            username=username,
            session_id=session_id,
            kb_id=str(telemetry.get("kb_id") or "default"),
            route=str(telemetry.get("route") or "direct_chat"),
            cache_hit=bool(telemetry.get("cache_hit", False)),
            cache_match_type=str(telemetry.get("cache_match_type") or "miss"),
            cache_similarity=telemetry.get("cache_similarity"),
            mcp_used=bool(telemetry.get("mcp_used", False)),
            hitl_triggered=bool(telemetry.get("hitl_triggered", False)),
            groundedness_score=telemetry.get("groundedness_score"),
            input_tokens=int(telemetry.get("input_tokens") or 0),
            output_tokens=int(telemetry.get("output_tokens") or 0),
            total_tokens=int(telemetry.get("total_tokens") or 0),
            estimated_cost_cny=float(telemetry.get("estimated_cost_cny") or 0.0),
            ttft_ms=telemetry.get("ttft_ms"),
            total_latency_ms=float(telemetry.get("total_latency_ms") or 0.0),
            stage_timings_json=dict(telemetry.get("stage_timings_ms") or {}),
            query_preview=(query_preview or "").strip()[:190],
        )
        db.add(row)
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def submit_feedback(
    *,
    request_id: str,
    username: str,
    rating: int,
    comment: str = "",
    is_admin: bool = False,
) -> Optional[dict[str, Any]]:
    """Record thumbs-up (+1) or thumbs-down (-1) user feedback onto RequestTelemetry."""
    if rating not in (-1, 1):
        raise ValueError("rating 必须为 1（赞）或 -1（踩）")
    db = database_module.SessionLocal()
    try:
        q = db.query(RequestTelemetry).filter(RequestTelemetry.request_id == request_id)
        if not is_admin:
            q = q.filter(RequestTelemetry.username == username)
        row = q.first()
        if row is None:
            return None
        row.user_rating = int(rating)
        row.feedback_comment = (comment or "").strip()[:500] or None
        db.commit()
        return {
            "request_id": row.request_id,
            "rating": int(row.user_rating),
            "comment": row.feedback_comment or "",
        }
    finally:
        db.close()


def get_metrics_summary(
    *,
    username: Optional[str] = None,
    limit_recent: int = 20,
) -> dict[str, Any]:
    """Aggregate real observability KPIs, latency percentiles, route mix, and recent waterfalls."""
    db = database_module.SessionLocal()
    try:
        q = db.query(RequestTelemetry)
        if username:
            q = q.filter(RequestTelemetry.username == username)
        rows = q.order_by(RequestTelemetry.created_at.desc()).limit(500).all()
    finally:
        db.close()

    total_requests = len(rows)
    cache_hits = sum(1 for r in rows if r.cache_hit)
    exact_hits = sum(1 for r in rows if r.cache_hit and r.cache_match_type == "exact")
    semantic_hits = sum(1 for r in rows if r.cache_hit and r.cache_match_type == "semantic")
    mcp_calls = sum(1 for r in rows if r.mcp_used)
    hitl_count = sum(1 for r in rows if r.hitl_triggered)

    latencies = [float(r.total_latency_ms) for r in rows if r.total_latency_ms is not None]
    miss_latencies = [float(r.total_latency_ms) for r in rows if not r.cache_hit and r.total_latency_ms is not None]
    hit_latencies = [float(r.total_latency_ms) for r in rows if r.cache_hit and r.total_latency_ms is not None]
    ttfts = [float(r.ttft_ms) for r in rows if r.ttft_ms is not None]
    scores = [float(r.groundedness_score) for r in rows if r.groundedness_score is not None]
    feedback_up = sum(1 for r in rows if r.user_rating == 1)
    feedback_down = sum(1 for r in rows if r.user_rating == -1)
    total_feedback = feedback_up + feedback_down
    satisfaction_rate = round(feedback_up / total_feedback, 4) if total_feedback > 0 else None

    route_counts = dict(Counter(r.route or "unknown" for r in rows))
    kb_counts = dict(Counter(r.kb_id or "default" for r in rows))
    total_input_tokens = sum(int(r.input_tokens or 0) for r in rows)
    total_output_tokens = sum(int(r.output_tokens or 0) for r in rows)
    total_tokens = sum(int(r.total_tokens or 0) for r in rows)
    total_cost_cny = round(sum(float(r.estimated_cost_cny or 0.0) for r in rows), 6)

    recent = [
        {
            "request_id": r.request_id,
            "username": r.username,
            "session_id": r.session_id,
            "kb_id": r.kb_id,
            "route": r.route,
            "cache_hit": bool(r.cache_hit),
            "cache_match_type": r.cache_match_type,
            "cache_similarity": r.cache_similarity,
            "mcp_used": bool(r.mcp_used),
            "hitl_triggered": bool(r.hitl_triggered),
            "groundedness_score": r.groundedness_score,
            "input_tokens": int(r.input_tokens or 0),
            "output_tokens": int(r.output_tokens or 0),
            "total_tokens": int(r.total_tokens or 0),
            "estimated_cost_cny": round(float(r.estimated_cost_cny or 0.0), 6),
            "ttft_ms": r.ttft_ms,
            "total_latency_ms": round(float(r.total_latency_ms or 0.0), 2),
            "stage_timings_ms": r.stage_timings_json or {},
            "query_preview": r.query_preview or "",
            "user_rating": r.user_rating,
            "feedback_comment": r.feedback_comment,
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
        for r in rows[: max(1, min(limit_recent, 100))]
    ]

    return {
        "total_requests": total_requests,
        "cache_hits": cache_hits,
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
        "cache_hit_rate": round(cache_hits / total_requests, 4) if total_requests else 0.0,
        "mcp_calls": mcp_calls,
        "hitl_triggers": hitl_count,
        "p50_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(_percentile(latencies, 95), 2) if latencies else 0.0,
        "avg_cache_miss_latency_ms": round(sum(miss_latencies) / len(miss_latencies), 2) if miss_latencies else 0.0,
        "avg_cache_hit_latency_ms": round(sum(hit_latencies) / len(hit_latencies), 2) if hit_latencies else 0.0,
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
        "avg_groundedness_score": round(sum(scores) / len(scores), 4) if scores else None,
        "feedback_up": feedback_up,
        "feedback_down": feedback_down,
        "satisfaction_rate": satisfaction_rate,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "total_estimated_cost_cny": total_cost_cny,
        "route_distribution": route_counts,
        "kb_distribution": kb_counts,
        "semantic_cache_live": semantic_cache.get_stats(),
        "recent_requests": recent,
    }
