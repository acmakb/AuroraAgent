"""MCP 2.4 server discovery & capability probe routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from core.auth import get_current_user
from db.models import User
from mcp_integration.gateway import MCP_ENABLED, mcp_gateway
from schemas.kb import MCPServerListResponse, MCPServerStatus

router = APIRouter(prefix="/mcp", tags=["mcp"])


@router.get("/servers", response_model=MCPServerListResponse)
async def list_mcp_servers(
    refresh: bool = Query(False, description="是否跳过缓存实时探测 MCP 服务工具与资源列表"),
    _: User = Depends(get_current_user),
):
    """实时发现并展示配置化 MCP 2.4+ 工具服务端状态、暴露工具 Schema 与资源。"""
    try:
        servers = await mcp_gateway.alist_servers(force_refresh=refresh)
        return MCPServerListResponse(
            enabled=MCP_ENABLED,
            servers=[MCPServerStatus(**item) for item in servers],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"MCP 服务发现失败: {exc}") from exc
