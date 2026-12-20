"""Aggregated FastAPI API router combining all domain sub-routers."""

from fastapi import APIRouter

from api.auth import router as auth_router
from api.chat import router as chat_router
from api.documents import router as documents_router
from api.health import router as health_router
from api.knowledge_bases import router as kb_router
from api.mcp import router as mcp_router
from api.metrics import router as metrics_router
from api.sessions import router as sessions_router

router = APIRouter()
router.include_router(health_router)
router.include_router(auth_router)
router.include_router(sessions_router)
router.include_router(chat_router)
router.include_router(kb_router)
router.include_router(documents_router)
router.include_router(metrics_router)
router.include_router(mcp_router)

__all__ = ["router"]
