"""Session history management and message feedback routes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from api import deps
from core.auth import get_current_user
from db.models import User
from schemas.chat import (
    FeedbackRequest,
    FeedbackResponse,
    MessageInfo,
    SessionDeleteResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
    SessionRenameRequest,
    SessionRenameResponse,
)
from services.telemetry import submit_feedback

router = APIRouter(tags=["sessions"])


@router.get("/sessions/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(session_id: str, current_user: User = Depends(get_current_user)):
    try:
        messages = [
            MessageInfo(
                type=msg["type"],
                content=msg["content"],
                timestamp=msg["timestamp"],
                rag_trace=msg.get("rag_trace"),
            )
            for msg in deps.storage.get_session_messages(current_user.username, session_id)
        ]
        return SessionMessagesResponse(messages=messages)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(current_user: User = Depends(get_current_user)):
    try:
        sessions = [SessionInfo(**item) for item in deps.storage.list_session_infos(current_user.username)]
        sessions.sort(key=lambda item: item.updated_at, reverse=True)
        return SessionListResponse(sessions=sessions)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.patch("/sessions/{session_id}", response_model=SessionRenameResponse)
async def rename_session(
    session_id: str,
    request: SessionRenameRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        try:
            new_title = deps.storage.rename_session(current_user.username, session_id, request.title)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if new_title is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionRenameResponse(session_id=session_id, title=new_title, message="会话已重命名")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(session_id: str, current_user: User = Depends(get_current_user)):
    try:
        deleted = deps.storage.delete_session(current_user.username, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionDeleteResponse(session_id=session_id, message="会话已删除")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/feedback", response_model=FeedbackResponse)
async def record_feedback(
    request: FeedbackRequest,
    current_user: User = Depends(get_current_user),
):
    """记录用户对回复的点赞（+1）或点踩（-1）反馈，用于满意度统计与 Bad-Case 沉淀。"""
    try:
        try:
            updated = await asyncio.to_thread(
                submit_feedback,
                request_id=request.request_id,
                username=current_user.username,
                rating=request.rating,
                comment=request.comment or "",
                is_admin=(current_user.role == "admin"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="未找到对应的请求记录")
        return FeedbackResponse(
            request_id=updated["request_id"],
            rating=updated["rating"],
            message="感谢你的反馈",
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"反馈保存失败: {exc}") from exc
