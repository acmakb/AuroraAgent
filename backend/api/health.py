"""Liveness and readiness probes (/healthz, /readyz)."""

from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from api import deps
from db import database as database_module

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz():
    """Lightweight liveness probe for Docker / Kubernetes / load balancers."""
    return {"status": "ok", "service": "aurora-agent", "version": "0.2.0"}


@router.get("/readyz")
async def readyz():
    """Readiness probe checking PostgreSQL, Redis, and Milvus connectivity & latency."""

    def _probe_all() -> dict:
        checks: dict[str, dict] = {}

        t0 = time.perf_counter()
        try:
            with database_module.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            checks["postgres"] = {
                "status": "ok",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            checks["postgres"] = {
                "status": "error",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc)[:180],
            }

        t1 = time.perf_counter()
        redis_ok = deps.redis_cache.ping()
        checks["redis"] = {
            "status": "ok" if redis_ok else "degraded",
            "latency_ms": round((time.perf_counter() - t1) * 1000.0, 2),
        }

        t2 = time.perf_counter()
        try:
            client = deps.milvus_manager._get_client()
            has_col = (
                bool(client.has_collection(deps.milvus_manager.collection_name))
                if hasattr(client, "has_collection")
                else True
            )
            checks["milvus"] = {
                "status": "ok",
                "collection": deps.milvus_manager.collection_name,
                "collection_exists": has_col,
                "latency_ms": round((time.perf_counter() - t2) * 1000.0, 2),
            }
        except Exception as exc:
            checks["milvus"] = {
                "status": "degraded",
                "latency_ms": round((time.perf_counter() - t2) * 1000.0, 2),
                "error": str(exc)[:180],
            }

        pg_ok = checks["postgres"]["status"] == "ok"
        all_ok = pg_ok and checks["redis"]["status"] == "ok" and checks["milvus"]["status"] == "ok"
        overall = "ready" if all_ok else ("degraded" if pg_ok else "not_ready")
        return {"status": overall, "checks": checks}

    report = await asyncio.to_thread(_probe_all)
    http_status = 200 if report["status"] in ("ready", "degraded") else 503
    return JSONResponse(status_code=http_status, content=report)
