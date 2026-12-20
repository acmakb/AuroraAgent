"""Multi-Knowledge-Base tenant management routes (/kbs)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from api import deps
from core.auth import get_current_user
from db.models import User
from schemas.kb import (
    KnowledgeBaseCreateRequest,
    KnowledgeBaseDeleteResponse,
    KnowledgeBaseInfo,
    KnowledgeBaseListResponse,
)

router = APIRouter(prefix="/kbs", tags=["knowledge-bases"])


@router.get("", response_model=KnowledgeBaseListResponse)
async def list_knowledge_bases(current_user: User = Depends(get_current_user)):
    """列出当前用户可见的知识库（支持公开共享知识库 + 私有租户知识库隔离）。"""
    try:
        items = await asyncio.to_thread(
            deps.kb_service.list_kbs,
            current_user,
            milvus_manager=deps.milvus_manager,
        )
        return KnowledgeBaseListResponse(knowledge_bases=[KnowledgeBaseInfo(**item) for item in items])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取知识库列表失败: {exc}") from exc


@router.post("", response_model=KnowledgeBaseInfo)
async def create_knowledge_base(
    request: KnowledgeBaseCreateRequest,
    current_user: User = Depends(get_current_user),
):
    """创建新的隔离知识库（普通用户可建私有知识库，管理员可建公开/私有知识库）。"""
    is_public = bool(request.is_public) if current_user.role == "admin" else False
    item = await asyncio.to_thread(
        deps.kb_service.create_kb,
        name=request.name,
        description=request.description or "",
        owner_username=current_user.username,
        is_public=is_public,
        kb_id=request.kb_id,
    )
    return KnowledgeBaseInfo(**item)


@router.delete("/{kb_id}", response_model=KnowledgeBaseDeleteResponse)
async def delete_knowledge_base(kb_id: str, current_user: User = Depends(get_current_user)):
    """级联删除指定知识库的元数据、Milvus 向量、PostgreSQL 父块与语义缓存。"""
    result = await asyncio.to_thread(
        deps.kb_service.delete_kb,
        kb_id,
        current_user,
        milvus_manager=deps.milvus_manager,
        parent_chunk_store=deps.parent_chunk_store,
        semantic_cache=deps.semantic_cache,
    )
    return KnowledgeBaseDeleteResponse(**result)
