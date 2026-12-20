import asyncio
import json
import os
import re
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import text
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
from cache import cache as redis_cache
from chat_attachments import prepare_chat_attachments
import database as database_module
from document_loader import DocumentLoader
from embedding import embedding_service
from ingestion import DocumentIngestionService
from kb_service import DEFAULT_KB_ID, kb_service, normalize_kb_id
from mcp_gateway import MCP_ENABLED, mcp_gateway
from milvus_client import MilvusManager
from milvus_writer import MilvusWriter
from models import User
from parent_chunk_store import ParentChunkStore
from rate_limit import (
    RATE_LIMIT_AUTH_PER_MIN,
    RATE_LIMIT_CHAT_PER_MIN,
    extract_client_ip,
    rate_limiter,
)
from schemas import (
    AuthResponse,
    CacheClearResponse,
    ChatRequest,
    ChatResponse,
    ChatResumeRequest,
    CurrentUserResponse,
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
    FeedbackRequest,
    FeedbackResponse,
    IngestionJobInfo,
    IngestionJobListResponse,
    KnowledgeBaseCreateRequest,
    KnowledgeBaseDeleteResponse,
    KnowledgeBaseInfo,
    KnowledgeBaseListResponse,
    LoginRequest,
    MCPServerListResponse,
    MCPServerStatus,
    MessageInfo,
    MetricsSummaryResponse,
    RegisterRequest,
    SessionDeleteResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
    SessionRenameRequest,
    SessionRenameResponse,
)
from security import resolve_confined_path, sanitize_filename
from semantic_cache import semantic_cache
from telemetry import get_metrics_summary, submit_feedback

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
UPLOAD_DIR = DATA_DIR / "documents"

ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".md", ".markdown", ".txt"}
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


def _remove_bm25_stats_for_filename(filename: str, kb_id: str | None = None) -> None:
    if milvus_manager.supports_native_bm25():
        return
    try:
        rows = milvus_manager.query_by_filename(
            filename=filename,
            output_fields=["text"],
            kb_id=kb_id,
        )
    except TypeError:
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


@router.get("/healthz")
async def healthz():
    """Lightweight liveness probe for Docker / Kubernetes / load balancers."""
    return {"status": "ok", "service": "aurora-agent", "version": "0.2.0"}


@router.get("/readyz")
async def readyz():
    """Readiness probe checking PostgreSQL, Redis, and Milvus connectivity & latency."""
    def _probe_all() -> dict:
        checks: dict[str, dict] = {}

        # 1. PostgreSQL (critical dependency)
        t0 = time.perf_counter()
        try:
            with database_module.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            checks["postgres"] = {"status": "ok", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        except Exception as exc:
            checks["postgres"] = {
                "status": "error",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc)[:180],
            }

        # 2. Redis (cache + semantic cache + distributed rate limiter)
        t1 = time.perf_counter()
        redis_ok = redis_cache.ping()
        checks["redis"] = {
            "status": "ok" if redis_ok else "degraded",
            "latency_ms": round((time.perf_counter() - t1) * 1000.0, 2),
        }

        # 3. Milvus vector engine
        t2 = time.perf_counter()
        try:
            client = milvus_manager._get_client()
            has_col = bool(client.has_collection(milvus_manager.collection_name)) if hasattr(client, "has_collection") else True
            checks["milvus"] = {
                "status": "ok",
                "collection": milvus_manager.collection_name,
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


@router.post("/auth/register", response_model=AuthResponse)
async def register(
    request: RegisterRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    rate_limiter.enforce(
        scope="auth_register",
        identifier=extract_client_ip(http_request),
        limit=RATE_LIMIT_AUTH_PER_MIN,
        window_seconds=60,
        detail="注册请求过于频繁",
    )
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
async def login(
    request: LoginRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    rate_limiter.enforce(
        scope="auth_login",
        identifier=extract_client_ip(http_request),
        limit=RATE_LIMIT_AUTH_PER_MIN,
        window_seconds=60,
        detail="登录尝试过于频繁",
    )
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


@router.patch("/sessions/{session_id}", response_model=SessionRenameResponse)
async def rename_session(
    session_id: str,
    request: SessionRenameRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        try:
            new_title = storage.rename_session(current_user.username, session_id, request.title)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if new_title is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionRenameResponse(session_id=session_id, title=new_title, message="会话已重命名")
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
    rate_limiter.enforce(
        scope="chat",
        identifier=current_user.username,
        limit=RATE_LIMIT_CHAT_PER_MIN,
        window_seconds=60,
        detail="对话请求过于频繁",
    )
    try:
        session_id = request.session_id or "default_session"
        kb = kb_service.assert_kb_access(request.kb_id or DEFAULT_KB_ID, current_user)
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

    rate_limiter.enforce(
        scope="chat",
        identifier=current_user.username,
        limit=RATE_LIMIT_CHAT_PER_MIN,
        window_seconds=60,
        detail="对话请求过于频繁",
    )
    kb = kb_service.assert_kb_access(kb_id, current_user)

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


@router.get("/kbs", response_model=KnowledgeBaseListResponse)
async def list_knowledge_bases(current_user: User = Depends(get_current_user)):
    """列出当前用户可见的知识库（支持公开共享知识库 + 私有租户知识库隔离）。"""
    try:
        items = await asyncio.to_thread(kb_service.list_kbs, current_user, milvus_manager=milvus_manager)
        return KnowledgeBaseListResponse(knowledge_bases=[KnowledgeBaseInfo(**item) for item in items])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取知识库列表失败: {exc}") from exc


@router.post("/kbs", response_model=KnowledgeBaseInfo)
async def create_knowledge_base(
    request: KnowledgeBaseCreateRequest,
    current_user: User = Depends(get_current_user),
):
    """创建新的隔离知识库（普通用户可建私有知识库，管理员可建公开/私有知识库）。"""
    is_public = bool(request.is_public) if current_user.role == "admin" else False
    item = await asyncio.to_thread(
        kb_service.create_kb,
        name=request.name,
        description=request.description or "",
        owner_username=current_user.username,
        is_public=is_public,
        kb_id=request.kb_id,
    )
    return KnowledgeBaseInfo(**item)


@router.delete("/kbs/{kb_id}", response_model=KnowledgeBaseDeleteResponse)
async def delete_knowledge_base(kb_id: str, current_user: User = Depends(get_current_user)):
    """级联删除指定知识库的元数据、Milvus 向量、PostgreSQL 父块与语义缓存。"""
    result = await asyncio.to_thread(
        kb_service.delete_kb,
        kb_id,
        current_user,
        milvus_manager=milvus_manager,
        parent_chunk_store=parent_chunk_store,
        semantic_cache=semantic_cache,
    )
    return KnowledgeBaseDeleteResponse(**result)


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
        await asyncio.to_thread(semantic_cache.invalidate_all)
        return CacheClearResponse(kb_id="all", message="已清空全部知识库的 Redis 语义缓存")
    try:
        safe_kb_id = normalize_kb_id(kb_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await asyncio.to_thread(semantic_cache.invalidate_kb, safe_kb_id)
    return CacheClearResponse(kb_id=safe_kb_id, message=f"已清空知识库 {safe_kb_id} 的 Redis 语义缓存")


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    kb_id: str = Query(DEFAULT_KB_ID, description="按知识库 ID 过滤文档"),
    current_user: User = Depends(get_current_user),
):
    try:
        kb = kb_service.assert_kb_access(kb_id, current_user)
        milvus_manager.init_collection()
        results = milvus_manager.query_by_kb(
            kb_id=kb["kb_id"],
            output_fields=["filename", "file_type"],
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
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {exc}") from exc


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    kb_id: str = Query(DEFAULT_KB_ID, description="目标知识库 ID"),
    sync: bool = Query(False, description="是否等待入库任务同步完成；默认异步排队立即返回"),
    contextual: bool | None = Query(None, description="是否启用 Contextual Retrieval 上下文增强"),
    current_user: User = Depends(get_current_user),
):
    try:
        try:
            filename = sanitize_filename(
                file.filename or "",
                allowed_extensions=ALLOWED_DOCUMENT_EXTENSIONS,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        kb = kb_service.assert_kb_access(kb_id, current_user, require_write=True)
        resolved_kb = kb["kb_id"]
        try:
            target_dir = UPLOAD_DIR if resolved_kb == DEFAULT_KB_ID else (UPLOAD_DIR / resolved_kb)
            file_path = resolve_confined_path(target_dir, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        os.makedirs(target_dir, exist_ok=True)
        file_size = await _write_upload_atomically(file, file_path, MAX_DOCUMENT_UPLOAD_BYTES)

        if sync:
            job = await asyncio.to_thread(
                ingestion_service.run_ingestion_sync,
                file_path,
                filename,
                kb_id=resolved_kb,
                file_size=file_size,
                created_by=current_user.username,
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
                    f"成功上传并处理 {filename}（知识库 {resolved_kb}），"
                    f"叶子分块 {job.get('leaf_chunks', 0)} 个，父级分块 {job.get('parent_chunks', 0)} 个"
                ),
                kb_id=resolved_kb,
                job_id=job.get("job_id"),
                status=job.get("status", "completed"),
                file_hash=job.get("file_hash"),
                contextual_enabled=job.get("contextual_enabled"),
            )

        job = await asyncio.to_thread(
            ingestion_service.enqueue_ingestion,
            file_path,
            filename,
            kb_id=resolved_kb,
            file_size=file_size,
            created_by=current_user.username,
            contextual_enabled=contextual,
        )
        return DocumentUploadResponse(
            filename=filename,
            chunks_processed=0,
            message=f"文档 {filename} 已提交后台异步入库队列（知识库 {resolved_kb} · 任务 {job['job_id'][:8]}）",
            kb_id=resolved_kb,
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
    kb_id: str | None = Query(None, description="可选按知识库 ID 过滤"),
    current_user: User = Depends(get_current_user),
):
    try:
        resolved_kb = None
        if kb_id:
            kb = kb_service.assert_kb_access(kb_id, current_user)
            resolved_kb = kb["kb_id"]
        created_by = None if current_user.role == "admin" else current_user.username
        jobs = await asyncio.to_thread(
            ingestion_service.list_jobs,
            limit,
            kb_id=resolved_kb,
            created_by=created_by,
        )
        return IngestionJobListResponse(jobs=[IngestionJobInfo(**job) for job in jobs])
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取入库任务列表失败: {exc}") from exc


@router.get("/documents/jobs/{job_id}", response_model=IngestionJobInfo)
async def get_ingestion_job(job_id: str, current_user: User = Depends(get_current_user)):
    try:
        job = await asyncio.to_thread(ingestion_service.get_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="入库任务不存在")
        if current_user.role != "admin" and job.get("created_by") != current_user.username:
            raise HTTPException(status_code=403, detail="无权查看该入库任务")
        return IngestionJobInfo(**job)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取入库任务状态失败: {exc}") from exc


@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(
    filename: str,
    kb_id: str = Query(DEFAULT_KB_ID, description="所属知识库 ID"),
    current_user: User = Depends(get_current_user),
):
    try:
        try:
            safe_filename = sanitize_filename(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        kb = kb_service.assert_kb_access(kb_id, current_user, require_write=True)
        resolved_kb = kb["kb_id"]

        milvus_manager.init_collection()

        _remove_bm25_stats_for_filename(safe_filename, kb_id=resolved_kb)
        try:
            result = milvus_manager.delete_by_filename(safe_filename, kb_id=resolved_kb)
        except TypeError:
            result = milvus_manager.delete_by_filename(safe_filename)
        try:
            parent_chunk_store.delete_by_filename(safe_filename, kb_id=resolved_kb)
        except TypeError:
            parent_chunk_store.delete_by_filename(safe_filename)

        semantic_cache.invalidate_kb(resolved_kb)

        return DocumentDeleteResponse(
            filename=safe_filename,
            chunks_deleted=result.get("delete_count", 0) if isinstance(result, dict) else 0,
            message=f"成功删除知识库 {resolved_kb} 中文档 {safe_filename} 的向量数据并已刷新语义缓存",
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {exc}") from exc
