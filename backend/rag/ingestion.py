"""Asynchronous document ingestion pipeline with job tracking, SHA-256 hashing, and Contextual Retrieval."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import threading
from typing import Optional
from uuid import uuid4

from db import database as database_module
from db.models import IngestionJob
from rag.contextual_enrichment import CONTEXTUAL_RETRIEVAL_ENABLED, enrich_chunks_with_context
from rag.document_loader import DocumentLoader
from rag.embedding import EmbeddingService, embedding_service as default_embedding_service
from rag.milvus_client import MilvusManager
from rag.milvus_writer import MilvusWriter
from rag.parent_chunk_store import ParentChunkStore
from services.semantic_cache import semantic_cache as default_semantic_cache

logger = logging.getLogger(__name__)


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def compute_file_sha256(file_path: Path | str) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            block = fh.read(1024 * 1024)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


class DocumentIngestionService:
    """Non-blocking background document ingestion coordinator backed by PostgreSQL job state."""

    def __init__(
        self,
        *,
        loader: Optional[DocumentLoader] = None,
        parent_chunk_store: Optional[ParentChunkStore] = None,
        milvus_manager: Optional[MilvusManager] = None,
        milvus_writer: Optional[MilvusWriter] = None,
        embedding_service: Optional[EmbeddingService] = None,
        max_workers: Optional[int] = None,
    ):
        self.loader = loader or DocumentLoader()
        self.parent_chunk_store = parent_chunk_store or ParentChunkStore()
        self.milvus_manager = milvus_manager or MilvusManager()
        self.embedding_service = embedding_service or default_embedding_service
        self.milvus_writer = milvus_writer or MilvusWriter(
            embedding_service=self.embedding_service,
            milvus_manager=self.milvus_manager,
        )
        worker_count = max_workers if max_workers is not None else int(os.getenv("INGESTION_MAX_WORKERS", "2"))
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, worker_count),
            thread_name_prefix="aurora-ingest",
        )
        self._file_locks_guard = threading.Lock()
        self._file_locks: dict[str, threading.Lock] = {}

    def _get_file_lock(self, filename: str) -> threading.Lock:
        with self._file_locks_guard:
            lock = self._file_locks.get(filename)
            if lock is None:
                lock = threading.Lock()
                self._file_locks[filename] = lock
            return lock

    @staticmethod
    def _serialize_job(job: IngestionJob) -> dict:
        return {
            "job_id": job.job_id,
            "kb_id": getattr(job, "kb_id", None) or "default",
            "filename": job.filename,
            "file_hash": job.file_hash,
            "file_size": int(job.file_size or 0),
            "status": job.status,
            "progress": int(job.progress or 0),
            "stage_message": job.stage_message or "",
            "leaf_chunks": int(job.leaf_chunks or 0),
            "parent_chunks": int(job.parent_chunks or 0),
            "contextual_enabled": bool(job.contextual_enabled),
            "error_message": job.error_message,
            "created_by": job.created_by,
            "created_at": job.created_at.isoformat() if job.created_at else "",
            "updated_at": job.updated_at.isoformat() if job.updated_at else "",
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        }

    def _create_job_record(
        self,
        *,
        kb_id: str,
        filename: str,
        file_hash: str,
        file_size: int,
        created_by: str,
        contextual_enabled: bool,
    ) -> dict:
        job_id = uuid4().hex
        now = _utcnow_naive()
        db = database_module.SessionLocal()
        try:
            job = IngestionJob(
                job_id=job_id,
                kb_id=kb_id or "default",
                filename=filename,
                file_hash=file_hash,
                file_size=file_size,
                status="queued",
                progress=5,
                stage_message="文档已进入异步入库队列，等待处理...",
                leaf_chunks=0,
                parent_chunks=0,
                contextual_enabled=contextual_enabled,
                error_message=None,
                created_by=created_by,
                created_at=now,
                updated_at=now,
                completed_at=None,
            )
            db.add(job)
            db.commit()
            return self._serialize_job(job)
        finally:
            db.close()

    def _update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        stage_message: Optional[str] = None,
        leaf_chunks: Optional[int] = None,
        parent_chunks: Optional[int] = None,
        error_message: Optional[str] = None,
        completed: bool = False,
    ) -> Optional[dict]:
        db = database_module.SessionLocal()
        try:
            job = db.query(IngestionJob).filter(IngestionJob.job_id == job_id).first()
            if not job:
                return None
            now = _utcnow_naive()
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = max(0, min(100, int(progress)))
            if stage_message is not None:
                job.stage_message = stage_message
            if leaf_chunks is not None:
                job.leaf_chunks = int(leaf_chunks)
            if parent_chunks is not None:
                job.parent_chunks = int(parent_chunks)
            if error_message is not None:
                job.error_message = error_message
            job.updated_at = now
            if completed:
                job.completed_at = now
            db.commit()
            return self._serialize_job(job)
        finally:
            db.close()

    def get_job(self, job_id: str) -> Optional[dict]:
        db = database_module.SessionLocal()
        try:
            job = db.query(IngestionJob).filter(IngestionJob.job_id == job_id).first()
            return self._serialize_job(job) if job else None
        finally:
            db.close()

    def list_jobs(
        self,
        limit: int = 20,
        *,
        kb_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> list[dict]:
        db = database_module.SessionLocal()
        try:
            q = db.query(IngestionJob)
            if kb_id:
                q = q.filter(IngestionJob.kb_id == kb_id)
            if created_by:
                q = q.filter(IngestionJob.created_by == created_by)
            rows = (
                q.order_by(IngestionJob.created_at.desc())
                .limit(max(1, min(limit, 100)))
                .all()
            )
            return [self._serialize_job(row) for row in rows]
        finally:
            db.close()

    def _execute_job(
        self,
        job_id: str,
        file_path: Path,
        filename: str,
        *,
        kb_id: str = "default",
        contextual_enabled: bool,
        contextual_mode: Optional[str] = None,
    ) -> dict:
        resolved_kb = (kb_id or "default").strip() or "default"
        file_lock = self._get_file_lock(f"{resolved_kb}:{filename}")
        with file_lock:
            try:
                self._update_job(
                    job_id,
                    status="parsing",
                    progress=15,
                    stage_message=f"正在解析文档 {filename} 并生成三级分块（知识库: {resolved_kb}）...",
                )
                try:
                    new_docs = self.loader.load_document(str(file_path), filename, kb_id=resolved_kb)
                except TypeError:
                    # Compatibility for lightweight test doubles with 2-arg load_document(path, filename)
                    new_docs = self.loader.load_document(str(file_path), filename)
                if not new_docs:
                    raise ValueError("文档处理失败，未提取到有效文本内容")
                for d in new_docs:
                    d.setdefault("kb_id", resolved_kb)

                leaf_count = sum(1 for d in new_docs if int(d.get("chunk_level", 0) or 0) == 3)
                if leaf_count == 0:
                    raise ValueError("文档处理失败，未生成可检索叶子分块")

                if contextual_enabled:
                    self._update_job(
                        job_id,
                        status="enriching",
                        progress=25,
                        stage_message=f"正在执行 Contextual Retrieval 上下文增强（共 {leaf_count} 个叶子块）...",
                    )

                    def _on_enrich_progress(done: int, total: int):
                        if done == total or done % max(1, total // 8) == 0:
                            pct = 25 + int(35 * (done / max(1, total)))
                            self._update_job(
                                job_id,
                                status="enriching",
                                progress=pct,
                                stage_message=f"Contextual Retrieval 上下文增强中 ({done}/{total})...",
                            )

                    enriched_docs = enrich_chunks_with_context(
                        new_docs,
                        enabled=True,
                        mode=contextual_mode,
                        progress_callback=_on_enrich_progress,
                    )
                else:
                    enriched_docs = enrich_chunks_with_context(new_docs, enabled=False)

                parent_docs = [d for d in enriched_docs if int(d.get("chunk_level", 0) or 0) in (1, 2)]
                leaf_docs = [d for d in enriched_docs if int(d.get("chunk_level", 0) or 0) == 3]

                self._update_job(
                    job_id,
                    status="indexing",
                    progress=65,
                    stage_message=f"正在清理旧索引并写入 {len(parent_docs)} 个父级分块与 {len(leaf_docs)} 个叶子向量...",
                    leaf_chunks=len(leaf_docs),
                    parent_chunks=len(parent_docs),
                )

                self.milvus_manager.init_collection()
                if not self.milvus_manager.supports_native_bm25():
                    try:
                        old_rows = self.milvus_manager.query_by_filename(
                            filename, output_fields=["text"], kb_id=resolved_kb
                        )
                        self.embedding_service.increment_remove_documents(
                            [row.get("text") or "" for row in old_rows]
                        )
                    except Exception:
                        pass

                try:
                    self.milvus_manager.delete_by_filename(filename, kb_id=resolved_kb)
                except TypeError:
                    self.milvus_manager.delete_by_filename(filename)
                except Exception:
                    pass
                try:
                    self.parent_chunk_store.delete_by_filename(filename, kb_id=resolved_kb)
                except TypeError:
                    self.parent_chunk_store.delete_by_filename(filename)
                except Exception:
                    pass

                self.parent_chunk_store.upsert_documents(parent_docs)

                def _on_write_progress(done: int, total: int):
                    pct = 72 + int(24 * (done / max(1, total)))
                    self._update_job(
                        job_id,
                        status="indexing",
                        progress=pct,
                        stage_message=f"正在写入 Milvus 向量与 BM25 全文索引 ({done}/{total})...",
                    )

                self.milvus_writer.write_documents(leaf_docs, progress_callback=_on_write_progress)

                # Invalidate Semantic Cache for this knowledge base so updated content is served immediately
                try:
                    default_semantic_cache.invalidate_kb(resolved_kb)
                except Exception:
                    pass

                result = self._update_job(
                    job_id,
                    status="completed",
                    progress=100,
                    stage_message=(
                        f"入库完成（{resolved_kb}）：叶子分块 {len(leaf_docs)} 个，父级分块 {len(parent_docs)} 个"
                        + ("（已启用 Contextual Retrieval）" if contextual_enabled else "")
                    ),
                    leaf_chunks=len(leaf_docs),
                    parent_chunks=len(parent_docs),
                    completed=True,
                )
                return result or self.get_job(job_id) or {}
            except Exception as exc:
                logger.exception("Ingestion job %s failed for %s", job_id, filename)
                failed = self._update_job(
                    job_id,
                    status="failed",
                    stage_message=f"入库失败: {exc}",
                    error_message=str(exc),
                    completed=True,
                )
                return failed or self.get_job(job_id) or {}

    def enqueue_ingestion(
        self,
        file_path: Path | str,
        filename: str,
        *,
        kb_id: str = "default",
        file_size: Optional[int] = None,
        created_by: str = "admin",
        contextual_enabled: Optional[bool] = None,
        contextual_mode: Optional[str] = None,
    ) -> dict:
        """Create an IngestionJob and submit processing to the bounded worker pool."""
        path_obj = Path(file_path)
        size = file_size if file_size is not None else path_obj.stat().st_size
        file_hash = compute_file_sha256(path_obj)
        resolved_kb = (kb_id or "default").strip() or "default"
        use_contextual = (
            CONTEXTUAL_RETRIEVAL_ENABLED if contextual_enabled is None else bool(contextual_enabled)
        )

        job = self._create_job_record(
            kb_id=resolved_kb,
            filename=filename,
            file_hash=file_hash,
            file_size=size,
            created_by=created_by,
            contextual_enabled=use_contextual,
        )
        self._executor.submit(
            self._execute_job,
            job["job_id"],
            path_obj,
            filename,
            kb_id=resolved_kb,
            contextual_enabled=use_contextual,
            contextual_mode=contextual_mode,
        )
        return job

    def run_ingestion_sync(
        self,
        file_path: Path | str,
        filename: str,
        *,
        kb_id: str = "default",
        file_size: Optional[int] = None,
        created_by: str = "admin",
        contextual_enabled: Optional[bool] = None,
        contextual_mode: Optional[str] = None,
    ) -> dict:
        """Execute the full ingestion pipeline synchronously while still recording an IngestionJob."""
        path_obj = Path(file_path)
        size = file_size if file_size is not None else path_obj.stat().st_size
        file_hash = compute_file_sha256(path_obj)
        resolved_kb = (kb_id or "default").strip() or "default"
        use_contextual = (
            CONTEXTUAL_RETRIEVAL_ENABLED if contextual_enabled is None else bool(contextual_enabled)
        )
        job = self._create_job_record(
            kb_id=resolved_kb,
            filename=filename,
            file_hash=file_hash,
            file_size=size,
            created_by=created_by,
            contextual_enabled=use_contextual,
        )
        return self._execute_job(
            job["job_id"],
            path_obj,
            filename,
            kb_id=resolved_kb,
            contextual_enabled=use_contextual,
            contextual_mode=contextual_mode,
        )

    def recover_stale_jobs(self, *, stale_after_seconds: int = 0) -> int:
        """Mark interrupted in-flight jobs as failed on startup so UI polling never hangs forever."""
        active_statuses = ("queued", "parsing", "enriching", "indexing")
        now = _utcnow_naive()
        db = database_module.SessionLocal()
        try:
            rows = (
                db.query(IngestionJob)
                .filter(IngestionJob.status.in_(active_statuses))
                .all()
            )
            recovered = 0
            for row in rows:
                if stale_after_seconds > 0 and row.updated_at is not None:
                    age = (now - row.updated_at).total_seconds()
                    if age < stale_after_seconds:
                        continue
                row.status = "failed"
                row.stage_message = "服务重启导致任务中断，请重新上传"
                row.error_message = "interrupted_by_server_restart"
                row.updated_at = now
                row.completed_at = now
                recovered += 1
            if recovered:
                db.commit()
            return recovered
        except Exception:
            db.rollback()
            return 0
        finally:
            db.close()

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
