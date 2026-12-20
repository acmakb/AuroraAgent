"""Document upload, listing, deletion, and async ingestion job polling routes."""

from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from api import deps
from core.auth import get_current_user
from core.security import resolve_confined_path, sanitize_filename
from db.models import User
from schemas.documents import (
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
    IngestionJobInfo,
    IngestionJobListResponse,
)
from services.kb_service import DEFAULT_KB_ID

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    kb_id: str = Query(DEFAULT_KB_ID, description="按知识库 ID 过滤文档"),
    current_user: User = Depends(get_current_user),
):
    try:
        kb = deps.kb_service.assert_kb_access(kb_id, current_user)
        deps.milvus_manager.init_collection()
        results = deps.milvus_manager.query_by_kb(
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


@router.post("/upload", response_model=DocumentUploadResponse)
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
                allowed_extensions=deps.ALLOWED_DOCUMENT_EXTENSIONS,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        kb = deps.kb_service.assert_kb_access(kb_id, current_user, require_write=True)
        resolved_kb = kb["kb_id"]
        try:
            target_dir = deps.UPLOAD_DIR if resolved_kb == DEFAULT_KB_ID else (deps.UPLOAD_DIR / resolved_kb)
            file_path = resolve_confined_path(target_dir, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        os.makedirs(target_dir, exist_ok=True)
        file_size = await deps.write_upload_atomically(file, file_path, deps.MAX_DOCUMENT_UPLOAD_BYTES)

        if sync:
            job = await asyncio.to_thread(
                deps.ingestion_service.run_ingestion_sync,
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
            deps.ingestion_service.enqueue_ingestion,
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


@router.get("/jobs", response_model=IngestionJobListResponse)
async def list_ingestion_jobs(
    limit: int = Query(20, ge=1, le=100),
    kb_id: str | None = Query(None, description="可选按知识库 ID 过滤"),
    current_user: User = Depends(get_current_user),
):
    try:
        resolved_kb = None
        if kb_id:
            kb = deps.kb_service.assert_kb_access(kb_id, current_user)
            resolved_kb = kb["kb_id"]
        created_by = None if current_user.role == "admin" else current_user.username
        jobs = await asyncio.to_thread(
            deps.ingestion_service.list_jobs,
            limit,
            kb_id=resolved_kb,
            created_by=created_by,
        )
        return IngestionJobListResponse(jobs=[IngestionJobInfo(**job) for job in jobs])
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取入库任务列表失败: {exc}") from exc


@router.get("/jobs/{job_id}", response_model=IngestionJobInfo)
async def get_ingestion_job(job_id: str, current_user: User = Depends(get_current_user)):
    try:
        job = await asyncio.to_thread(deps.ingestion_service.get_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="入库任务不存在")
        if current_user.role != "admin" and job.get("created_by") != current_user.username:
            raise HTTPException(status_code=403, detail="无权查看该入库任务")
        return IngestionJobInfo(**job)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取入库任务状态失败: {exc}") from exc


@router.delete("/{filename}", response_model=DocumentDeleteResponse)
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

        kb = deps.kb_service.assert_kb_access(kb_id, current_user, require_write=True)
        resolved_kb = kb["kb_id"]

        deps.milvus_manager.init_collection()

        deps.remove_bm25_stats_for_filename(safe_filename, kb_id=resolved_kb)
        try:
            result = deps.milvus_manager.delete_by_filename(safe_filename, kb_id=resolved_kb)
        except TypeError:
            result = deps.milvus_manager.delete_by_filename(safe_filename)
        try:
            deps.parent_chunk_store.delete_by_filename(safe_filename, kb_id=resolved_kb)
        except TypeError:
            deps.parent_chunk_store.delete_by_filename(safe_filename)

        deps.semantic_cache.invalidate_kb(resolved_kb)

        return DocumentDeleteResponse(
            filename=safe_filename,
            chunks_deleted=result.get("delete_count", 0) if isinstance(result, dict) else 0,
            message=f"成功删除知识库 {resolved_kb} 中文档 {safe_filename} 的向量数据并已刷新语义缓存",
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {exc}") from exc
