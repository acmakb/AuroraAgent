"""Chat, SSE streaming, and HITL checkpoint resume routes."""

from __future__ import annotations

import asyncio
import json
import re

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from agents.attachments import prepare_chat_attachments
from agents.runtime import chat_with_agent, chat_with_agent_stream, resume_agent_stream
from api import deps
from core import rate_limit as rate_limit_module
from core.auth import get_current_user
from db.models import User
from schemas.chat import ChatRequest, ChatResponse, ChatResumeRequest
from services.kb_service import DEFAULT_KB_ID

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, current_user: User = Depends(get_current_user)):
    deps.rate_limiter.enforce(
        scope="chat",
        identifier=current_user.username,
        limit=rate_limit_module.RATE_LIMIT_CHAT_PER_MIN,
        window_seconds=60,
        detail="对话请求过于频繁",
    )
    try:
        session_id = request.session_id or "default_session"
        kb = deps.kb_service.assert_kb_access(request.kb_id or DEFAULT_KB_ID, current_user)
        resp = await asyncio.to_thread(
            chat_with_agent,
            request.message,
            current_user.username,
            session_id,
            None,
            bool(request.require_approval),
            kb["kb_id"],
            bool(request.deep_research),
        )
        if isinstance(resp, dict):
            return ChatResponse(**resp)
        return ChatResponse(response=resp)
    except HTTPException:
        raise
    except Exception as exc:
        message = str(exc)
        match = re.search(r"Error code:\s*(\d{3})", message)
        if match:
            code = int(match.group(1))
            if code == 429:
                raise HTTPException(
                    status_code=429,
                    detail=f"上游模型服务触发限流或额度限制（429）。原始错误：{message}",
                ) from exc
            raise HTTPException(status_code=code, detail=message) from exc
        raise HTTPException(status_code=500, detail=message) from exc


@router.post("/stream")
async def chat_stream_endpoint(
    http_request: Request,
    current_user: User = Depends(get_current_user),
    message: str | None = Form(None),
    session_id: str | None = Form(None),
    kb_id: str | None = Form(None),
    require_approval: bool = Form(False),
    deep_research: bool = Form(False),
    files: list[UploadFile] | None = File(None),
):
    content_type = (http_request.headers.get("content-type") or "").lower()
    attachments: list[dict] = []

    if content_type.startswith("application/json"):
        payload = await http_request.json()
        message = (payload.get("message") or "").strip()
        session_id = payload.get("session_id") or "default_session"
        kb_id = payload.get("kb_id") or DEFAULT_KB_ID
        require_approval = bool(payload.get("require_approval", False))
        deep_research = bool(payload.get("deep_research", False))
    else:
        message = (message or "").strip()
        session_id = session_id or "default_session"
        kb_id = kb_id or DEFAULT_KB_ID
        attachments = await prepare_chat_attachments(files)

    if not message and not attachments:
        raise HTTPException(status_code=400, detail="消息内容和附件不能同时为空")

    deps.rate_limiter.enforce(
        scope="chat",
        identifier=current_user.username,
        limit=rate_limit_module.RATE_LIMIT_CHAT_PER_MIN,
        window_seconds=60,
        detail="对话请求过于频繁",
    )
    kb = deps.kb_service.assert_kb_access(kb_id, current_user)

    async def event_generator():
        try:
            async for chunk in chat_with_agent_stream(
                message,
                current_user.username,
                session_id,
                attachments,
                require_approval=require_approval,
                kb_id=kb["kb_id"],
                deep_research=deep_research,
            ):
                yield chunk
        except Exception as exc:
            error_data = {"type": "error", "content": str(exc)}
            yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/resume")
async def chat_resume_endpoint(
    request: ChatResumeRequest,
    current_user: User = Depends(get_current_user),
):
    """Human-in-the-Loop（HITL）审批恢复接口：从 PostgreSQL Checkpoint 继续执行暂停的 Multi-Agent 线程。"""
    session_id = (request.session_id or "").strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id 不能为空")

    async def event_generator():
        try:
            async for chunk in resume_agent_stream(
                current_user.username,
                session_id,
                approved=bool(request.approved),
                note=request.note or "",
            ):
                yield chunk
        except Exception as exc:
            error_data = {"type": "error", "content": str(exc)}
            yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
