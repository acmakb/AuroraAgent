"""Observability metrics summary and Semantic Cache administration routes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query

from api import deps
from core.auth import get_current_user, require_admin
from db.models import User
from schemas.telemetry import CacheClearResponse, MetricsSummaryResponse
from services.kb_service import normalize_kb_id
from services.telemetry import get_metrics_summary

router = APIRouter(tags=["observability"])


@router.get("/metrics/summary", response_model=MetricsSummaryResponse)
async def metrics_summary(
    limit: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
):
    """获取全链路可观测性指标：语义缓存命中率、P50/P95 延迟、TTFT、Token/成本与耗时瀑布记录。"""
    try:
        scope_user = None if current_user.role == "admin" else current_user.username
        data = await asyncio.to_thread(get_metrics_summary, username=scope_user, limit_recent=limit)
        return MetricsSummaryResponse(**data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取监控指标失败: {exc}") from exc


@router.delete("/cache/semantic", response_model=CacheClearResponse)
async def clear_semantic_cache(
    kb_id: str = Query("all", description="指定要清空的知识库 ID，或 'all' 清空全部"),
    _: User = Depends(require_admin),
):
    """手动清理 Redis 语义缓存（管理员）。"""
    if kb_id == "all":
        await asyncio.to_thread(deps.semantic_cache.invalidate_all)
        return CacheClearResponse(kb_id="all", message="已清空全部知识库的 Redis 语义缓存")
    try:
        safe_kb_id = normalize_kb_id(kb_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await asyncio.to_thread(deps.semantic_cache.invalidate_kb, safe_kb_id)
    return CacheClearResponse(kb_id=safe_kb_id, message=f"已清空知识库 {safe_kb_id} 的 Redis 语义缓存")
