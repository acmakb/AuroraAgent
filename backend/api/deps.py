"""Shared API singletons, upload security helpers, and centralized dependency bindings."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import HTTPException, UploadFile

from agents import runtime as agent_runtime
from core import cache as cache_module
from core import rate_limit as rate_limit_module
from core.config import UPLOAD_DIR as DEFAULT_UPLOAD_DIR
from rag.document_loader import DocumentLoader
from rag.embedding import embedding_service
from rag.ingestion import DocumentIngestionService
from rag.milvus_client import MilvusManager
from rag.milvus_writer import MilvusWriter
from rag.parent_chunk_store import ParentChunkStore
from services.kb_service import kb_service
from services.semantic_cache import semantic_cache

UPLOAD_DIR = DEFAULT_UPLOAD_DIR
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

redis_cache = cache_module.cache
rate_limiter = rate_limit_module.rate_limiter
storage = agent_runtime.storage

# Keep explicit references to shared services so tests/callers have one unified module to patch
__all__ = [
    "ALLOWED_DOCUMENT_EXTENSIONS",
    "MAX_DOCUMENT_UPLOAD_BYTES",
    "UPLOAD_DIR",
    "embedding_service",
    "ingestion_service",
    "kb_service",
    "loader",
    "milvus_manager",
    "milvus_writer",
    "parent_chunk_store",
    "rate_limiter",
    "redis_cache",
    "remove_bm25_stats_for_filename",
    "semantic_cache",
    "storage",
    "write_upload_atomically",
]


def remove_bm25_stats_for_filename(filename: str, kb_id: str | None = None) -> None:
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


async def write_upload_atomically(file: UploadFile, target_path: Path, max_bytes: int) -> int:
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
