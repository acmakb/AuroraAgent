"""Multi-Knowledge-Base (Multi-KB) tenant management with RBAC and isolation enforcement."""

from __future__ import annotations

import re
from typing import Optional
from uuid import uuid4

from fastapi import HTTPException

from db import database as database_module
from db.models import KnowledgeBase, User

DEFAULT_KB_ID = "default"
_KB_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def normalize_kb_id(raw_kb_id: Optional[str]) -> str:
    candidate = (raw_kb_id or DEFAULT_KB_ID).strip()
    if not candidate:
        return DEFAULT_KB_ID
    if not _KB_ID_RE.match(candidate):
        raise ValueError("kb_id 格式非法，仅支持字母、数字、下划线和连字符（最多 64 字符）")
    return candidate


class KnowledgeBaseService:
    """Manages multi-tenant knowledge base metadata, visibility checks, and cascade cleanup."""

    @staticmethod
    def _serialize(kb: KnowledgeBase, *, document_count: int = 0, chunk_count: int = 0) -> dict:
        return {
            "kb_id": kb.kb_id,
            "name": kb.name,
            "description": kb.description or "",
            "owner_username": kb.owner_username,
            "is_public": bool(kb.is_public),
            "document_count": int(document_count),
            "chunk_count": int(chunk_count),
            "created_at": kb.created_at.isoformat() if kb.created_at else "",
            "updated_at": kb.updated_at.isoformat() if kb.updated_at else "",
        }

    def ensure_default_kb(self) -> dict:
        db = database_module.SessionLocal()
        try:
            kb = db.query(KnowledgeBase).filter(KnowledgeBase.kb_id == DEFAULT_KB_ID).first()
            if kb is None:
                kb = KnowledgeBase(
                    kb_id=DEFAULT_KB_ID,
                    name="默认知识库",
                    description="系统默认共享知识库",
                    owner_username="system",
                    is_public=True,
                )
                db.add(kb)
                db.commit()
            return self._serialize(kb)
        finally:
            db.close()

    def get_kb(self, kb_id: str) -> Optional[dict]:
        try:
            safe_id = normalize_kb_id(kb_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if safe_id == DEFAULT_KB_ID:
            self.ensure_default_kb()
        db = database_module.SessionLocal()
        try:
            kb = db.query(KnowledgeBase).filter(KnowledgeBase.kb_id == safe_id).first()
            return self._serialize(kb) if kb else None
        finally:
            db.close()

    def assert_kb_access(
        self,
        kb_id: Optional[str],
        user: User,
        *,
        require_write: bool = False,
    ) -> dict:
        """Validate kb_id existence and enforce tenant isolation (public vs owner vs admin)."""
        try:
            safe_id = normalize_kb_id(kb_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        kb = self.get_kb(safe_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库不存在: {safe_id}")

        is_admin = getattr(user, "role", "user") == "admin"
        is_owner = kb["owner_username"] == getattr(user, "username", "")
        if require_write:
            if not (is_admin or (is_owner and safe_id != DEFAULT_KB_ID)):
                raise HTTPException(status_code=403, detail="无权修改该知识库")
        else:
            if not (is_admin or kb["is_public"] or is_owner):
                raise HTTPException(status_code=403, detail="无权访问该私有知识库")
        return kb

    def list_kbs(self, user: User, *, milvus_manager=None) -> list[dict]:
        self.ensure_default_kb()
        db = database_module.SessionLocal()
        try:
            rows = db.query(KnowledgeBase).order_by(KnowledgeBase.created_at.asc()).all()
            is_admin = getattr(user, "role", "user") == "admin"
            username = getattr(user, "username", "")
            visible = [
                kb for kb in rows if is_admin or kb.is_public or kb.owner_username == username
            ]
        finally:
            db.close()

        stats_by_kb: dict[str, dict[str, set | int]] = {}
        if milvus_manager is not None:
            try:
                milvus_manager.init_collection()
                chunks = milvus_manager.query(output_fields=["filename", "kb_id"], limit=10000)
                for item in chunks:
                    cid = str(item.get("kb_id") or DEFAULT_KB_ID)
                    bucket = stats_by_kb.setdefault(cid, {"files": set(), "chunks": 0})
                    if item.get("filename"):
                        bucket["files"].add(item["filename"])
                    bucket["chunks"] += 1
            except Exception:
                pass

        result = []
        for kb in visible:
            bucket = stats_by_kb.get(kb.kb_id) or {"files": set(), "chunks": 0}
            result.append(
                self._serialize(
                    kb,
                    document_count=len(bucket["files"]),
                    chunk_count=int(bucket["chunks"]),
                )
            )
        return result

    def create_kb(
        self,
        *,
        name: str,
        description: str = "",
        owner_username: str = "admin",
        is_public: bool = True,
        kb_id: Optional[str] = None,
    ) -> dict:
        clean_name = (name or "").strip()
        if not clean_name:
            raise HTTPException(status_code=400, detail="知识库名称不能为空")
        if len(clean_name) > 120:
            raise HTTPException(status_code=400, detail="知识库名称不能超过 120 字符")

        try:
            resolved_id = normalize_kb_id(kb_id) if kb_id else f"kb_{uuid4().hex[:10]}"
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        db = database_module.SessionLocal()
        try:
            if db.query(KnowledgeBase).filter(KnowledgeBase.kb_id == resolved_id).first():
                raise HTTPException(status_code=409, detail=f"知识库 ID 已存在: {resolved_id}")
            if db.query(KnowledgeBase).filter(KnowledgeBase.name == clean_name).first():
                raise HTTPException(status_code=409, detail=f"知识库名称已存在: {clean_name}")

            kb = KnowledgeBase(
                kb_id=resolved_id,
                name=clean_name,
                description=(description or "").strip()[:500],
                owner_username=owner_username,
                is_public=bool(is_public),
            )
            db.add(kb)
            db.commit()
            return self._serialize(kb)
        finally:
            db.close()

    def delete_kb(
        self,
        kb_id: str,
        user: User,
        *,
        milvus_manager=None,
        parent_chunk_store=None,
        semantic_cache=None,
    ) -> dict:
        try:
            safe_id = normalize_kb_id(kb_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if safe_id == DEFAULT_KB_ID:
            raise HTTPException(status_code=400, detail="不能删除系统默认知识库")
        self.assert_kb_access(safe_id, user, require_write=True)

        chunks_deleted = 0
        if milvus_manager is not None:
            try:
                milvus_manager.init_collection()
                res = milvus_manager.delete_by_kb(safe_id)
                chunks_deleted = int(res.get("delete_count", 0)) if isinstance(res, dict) else 0
            except Exception:
                pass
        if parent_chunk_store is not None:
            try:
                parent_chunk_store.delete_by_kb(safe_id)
            except Exception:
                pass
        if semantic_cache is not None:
            try:
                semantic_cache.invalidate_kb(safe_id)
            except Exception:
                pass

        db = database_module.SessionLocal()
        try:
            kb = db.query(KnowledgeBase).filter(KnowledgeBase.kb_id == safe_id).first()
            if kb:
                db.delete(kb)
                db.commit()
        finally:
            db.close()

        return {
            "kb_id": safe_id,
            "chunks_deleted": chunks_deleted,
            "message": f"已删除知识库 {safe_id} 及其全部向量与父级分块",
        }


kb_service = KnowledgeBaseService()
