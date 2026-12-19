import asyncio
import json
import os
import re
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from agent import chat_with_agent, chat_with_agent_stream, resume_agent_stream, storage
from auth import (
    authenticate_user,
    create_access_token,
    get_current_user,
    get_db,
    get_password_hash,
    require_admin,
    resolve_role,
)
from chat_attachments import prepare_chat_attachments
from document_loader import DocumentLoader
from embedding import embedding_service
from ingestion import DocumentIngestionService
from mcp_gateway import MCP_ENABLED, mcp_gateway
from milvus_client import MilvusManager
from milvus_writer import MilvusWriter
from models import User
from parent_chunk_store import ParentChunkStore
from schemas import (
    AuthResponse,
    ChatRequest,
    ChatResponse,
    ChatResumeRequest,
    CurrentUserResponse,
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
    IngestionJobInfo,
    IngestionJobListResponse,
    LoginRequest,
    MCPServerListResponse,
    MCPServerStatus,
    MessageInfo,
    RegisterRequest,
    SessionDeleteResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
)
from security import resolve_confined_path, sanitize_filename

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
UPLOAD_DIR = DATA_DIR / "documents"

ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".doc", ".docx", ".xls", ".xlsx"}
MAX_DOCUMENT_UPLOAD_BYTES = int(os.getenv("DOCUMENT_UPLOAD_MAX_BYTES", str(50 * 1024 * 1024)))
_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024

loader = DocumentLoader()
parent_chunk_store = ParentChunkStore()
milvus_manager = MilvusManager()
milvus_writer = MilvusWriter(embedding_service=embedding_service, milvus_manager=milvus_manager)
ingestion_service = DocumentIngestionService(
    loader=loader,
    parent_chunk_store=parent_chunk_store,
    milvus_manager=milvus_manager,
    milvus_writer=milvus_writer,
    embedding_service=embedding_service,
)

router = APIRouter()


def _remove_bm25_stats_for_filename(filename: str) -> None:
    if milvus_manager.supports_native_bm25():
        return
    rows = milvus_manager.query_by_filename(
        filename=filename,
        output_fields=["text"],
    )
    texts = [row.get("text") or "" for row in rows]
    embedding_service.increment_remove_documents(texts)


async def _write_upload_atomically(file: UploadFile, target_path: Path, max_bytes: int) -> int:
    """Stream-read an uploaded file with strict size cap and atomic replacement."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target_path.parent),
            prefix=".upload-",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            while True:
                chunk = await file.read(_UPLOAD_READ_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文档大小超过限制（最大 {max_bytes // (1024 * 1024)} MB）",
                    )
                tmp_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="上传文档内容不能为空")

        os.replace(tmp_path, target_path)
        tmp_path = None
        return total_bytes
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@router.post("/auth/register", response_model=AuthResponse)
async def register(request: RegisterRequest, db: Session = Depends(get_db)):
    username = (request.username or "").strip()
    password = (request.password or "").strip()
    if not username or not password:
        raise HTTPException(status_code=400, detail="用户名和密码不能为空")

    exists = db.query(User).filter(User.username == username).first()
    if exists:
        raise HTTPException(status_code=409, detail="用户名已存在")

    role = resolve_role(request.role, request.admin_code)
    user = User(username=username, password_hash=get_password_hash(password), role=role)
    db.add(user)
    db.commit()

    token = create_access_token(username=username, role=role)
    return AuthResponse(access_token=token, username=username, role=role)


@router.post("/auth/login", response_model=AuthResponse)
async def login(request: LoginRequest, db: Session = Depends(get_db)):
    user = authenticate_user(db, request.username, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    token = create_access_token(username=user.username, role=user.role)
    return AuthResponse(access_token=token, username=user.username, role=user.role)


@router.get("/auth/me", response_model=CurrentUserResponse)
async def me(current_user: User = Depends(get_current_user)):
    return CurrentUserResponse(username=current_user.username, role=current_user.role)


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
            for msg in storage.get_session_messages(current_user.username, session_id)
        ]
        return SessionMessagesResponse(messages=messages)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(current_user: User = Depends(get_current_user)):
    try:
        sessions = [SessionInfo(**item) for item in storage.list_session_infos(current_user.username)]
        sessions.sort(key=lambda item: item.updated_at, reverse=True)
        return SessionListResponse(sessions=sessions)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(session_id: str, current_user: User = Depends(get_current_user)):
    try:
        deleted = storage.delete_session(current_user.username, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionDeleteResponse(session_id=session_id, message="会话已删除")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, current_user: User = Depends(get_current_user)):
    try:
        session_id = request.session_id or "default_session"
        resp = await asyncio.to_thread(
            chat_with_agent,
            request.message,
            current_user.username,
            session_id,
            None,
            bool(request.require_approval),
        )
        if isinstance(resp, dict):
            return ChatResponse(**resp)
        return ChatResponse(response=resp)
    except Exception as exc:
        message = str(exc)
        match = re.search(r"Error code:\s*(\d{3})", message)
        if match:
            code = int(match.group(1))
            if code == 429:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "上游模型服务触发限流或额度限制（429）。"
                        f"原始错误：{message}"
                    ),
                ) from exc
            if code in (401, 403):
                raise HTTPException(status_code=code, detail=message) from exc
            raise HTTPException(status_code=code, detail=message) from exc
        raise HTTPException(status_code=500, detail=message) from exc


@router.post("/chat/stream")
async def chat_stream_endpoint(
    http_request: Request,
    current_user: User = Depends(get_current_user),
    message: str | None = Form(None),
    session_id: str | None = Form(None),
    require_approval: bool = Form(False),
    files: list[UploadFile] | None = File(None),
):
    content_type = (http_request.headers.get("content-type") or "").lower()
    attachments: list[dict] = []

    if content_type.startswith("application/json"):
        payload = await http_request.json()
        message = (payload.get("message") or "").strip()
        session_id = payload.get("session_id") or "default_session"
        require_approval = bool(payload.get("require_approval", False))
    else:
        message = (message or "").strip()
        session_id = session_id or "default_session"
        attachments = await prepare_chat_attachments(files)

    if not message and not attachments:
        raise HTTPException(status_code=400, detail="消息内容和附件不能同时为空")

    async def event_generator():
        try:
            async for chunk in chat_with_agent_stream(
                message,
                current_user.username,
                session_id,
                attachments,
                require_approval=require_approval,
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


@router.post("/chat/resume")
async def chat_resume_endpoint(
    request: ChatResumeRequest,
    current_user: User = Depends(get_current_user),
):
    """从 PostgreSQL Checkpoint 恢复当前用户的 HITL 中断任务（严格按登录用户隔离 thread_id）。"""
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


@router.get("/mcp/servers", response_model=MCPServerListResponse)
async def list_mcp_servers(
    refresh: bool = Query(False, description="是否重新连接 MCP Server 刷新工具与资源列表"),
    _: User = Depends(get_current_user),
):
    """查询动态发现的 Model Context Protocol (MCP 2.4+) 服务端及工具 Schema。"""
    try:
        servers = await mcp_gateway.alist_servers(force_refresh=refresh)
        return MCPServerListResponse(
            enabled=MCP_ENABLED,
            servers=[MCPServerStatus(**item) for item in servers],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"MCP 服务发现失败: {exc}") from exc


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(_: User = Depends(require_admin)):
    try:
        milvus_manager.init_collection()
        results = milvus_manager.query(
            output_fields=["filename", "file_type"],
            limit=10000,
        )

        file_stats: dict[str, dict] = {}
        for item in results:
            filename = item.get("filename", "")
            file_type = item.get("file_type", "")
            if filename not in file_stats:
                file_stats[filename] = {
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_count": 0,
                }
            file_stats[filename]["chunk_count"] += 1

        documents = [DocumentInfo(**stats) for stats in file_stats.values()]
        return DocumentListResponse(documents=documents)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {exc}") from exc


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    sync: bool = Query(False, description="是否等待入库任务同步完成；默认异步排队立即返回"),
    contextual: bool | None = Query(None, description="是否启用 Contextual Retrieval 上下文增强"),
    current_admin: User = Depends(require_admin),
):
    try:
        try:
            filename = sanitize_filename(
                file.filename or "",
                allowed_extensions=ALLOWED_DOCUMENT_EXTENSIONS,
            )
            file_path = resolve_confined_path(UPLOAD_DIR, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        file_size = await _write_upload_atomically(file, file_path, MAX_DOCUMENT_UPLOAD_BYTES)

        if sync:
            job = await asyncio.to_thread(
                ingestion_service.run_ingestion_sync,
                file_path,
                filename,
                file_size=file_size,
                created_by=current_admin.username,
                contextual_enabled=contextual,
            )
            if job.get("status") != "completed":
                raise HTTPException(
                    status_code=500,
                    detail=job.get("error_message") or "文档处理失败",
                )
            return DocumentUploadResponse(
                filename=filename,
                chunks_processed=int(job.get("leaf_chunks", 0)),
                message=(
                    f"成功上传并处理 {filename}，叶子分块 {job.get('leaf_chunks', 0)} 个，"
                    f"父级分块 {job.get('parent_chunks', 0)} 个"
                ),
                job_id=job.get("job_id"),
                status=job.get("status", "completed"),
                file_hash=job.get("file_hash"),
                contextual_enabled=job.get("contextual_enabled"),
            )

        job = await asyncio.to_thread(
            ingestion_service.enqueue_ingestion,
            file_path,
            filename,
            file_size=file_size,
            created_by=current_admin.username,
            contextual_enabled=contextual,
        )
        return DocumentUploadResponse(
            filename=filename,
            chunks_processed=0,
            message=f"文档 {filename} 已提交后台异步入库队列（任务 {job['job_id'][:8]}）",
            job_id=job["job_id"],
            status=job["status"],
            file_hash=job.get("file_hash"),
            contextual_enabled=job.get("contextual_enabled"),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"文档上传失败: {exc}") from exc


@router.get("/documents/jobs", response_model=IngestionJobListResponse)
async def list_ingestion_jobs(
    limit: int = Query(20, ge=1, le=100),
    _: User = Depends(require_admin),
):
    try:
        jobs = await asyncio.to_thread(ingestion_service.list_jobs, limit)
        return IngestionJobListResponse(jobs=[IngestionJobInfo(**job) for job in jobs])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取入库任务列表失败: {exc}") from exc


@router.get("/documents/jobs/{job_id}", response_model=IngestionJobInfo)
async def get_ingestion_job(job_id: str, _: User = Depends(require_admin)):
    try:
        job = await asyncio.to_thread(ingestion_service.get_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="入库任务不存在")
        return IngestionJobInfo(**job)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取入库任务状态失败: {exc}") from exc


@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(filename: str, _: User = Depends(require_admin)):
    try:
        try:
            safe_filename = sanitize_filename(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        milvus_manager.init_collection()

        _remove_bm25_stats_for_filename(safe_filename)
        result = milvus_manager.delete_by_filename(safe_filename)
        parent_chunk_store.delete_by_filename(safe_filename)

        return DocumentDeleteResponse(
            filename=safe_filename,
            chunks_deleted=result.get("delete_count", 0) if isinstance(result, dict) else 0,
            message=f"成功删除文档 {safe_filename} 的向量数据（本地文件保留）",
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {exc}") from exc
