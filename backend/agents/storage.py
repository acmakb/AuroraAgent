"""Incremental PostgreSQL + Redis Cache-Aside conversation storage."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError

from core import cache as cache_module
from db import database as database_module
from db.models import ChatMessage, ChatSession, User


def _derive_session_title(human_content: str, fallback: str = "新对话") -> str:
    """Derive a clean, concise session title from the first user turn."""
    raw = str(human_content or "")
    # Strip internal attachment metadata blocks before deriving title
    import re

    cleaned = re.sub(
        r"\[ATTACHMENTS_META\][\s\S]*?\[ATTACHMENTS_META_END\]",
        "",
        raw,
    )
    cleaned = re.sub(
        r"\[ATTACHMENT_CONTENT_BEGIN:[^\]]*\][\s\S]*?\[ATTACHMENT_CONTENT_END:[^\]]*\]",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or cleaned == "(已发送附件)":
        return fallback
    return cleaned[:36] + ("..." if len(cleaned) > 36 else "")


def _utcnow_naive() -> datetime:
    """Return naive UTC datetime compatible with existing PostgreSQL DateTime columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ConversationStorage:
    """对话存储（PostgreSQL 增量持久化 + Redis Cache-Aside）。"""

    @staticmethod
    def _messages_cache_key(user_id: str, session_id: str) -> str:
        return f"chat_messages:{user_id}:{session_id}"

    @staticmethod
    def _sessions_cache_key(user_id: str) -> str:
        return f"chat_sessions:{user_id}"

    @staticmethod
    def _to_langchain_messages(records: list[dict]) -> list:
        messages = []
        for msg_data in records:
            msg_type = msg_data.get("type")
            content = msg_data.get("content", "")
            if msg_type == "human":
                messages.append(HumanMessage(content=content))
            elif msg_type == "ai":
                messages.append(AIMessage(content=content))
            elif msg_type == "system":
                messages.append(SystemMessage(content=content))
        return messages

    @staticmethod
    def _get_or_create_session(
        db,
        user: User,
        session_id: str,
        metadata_updates: Optional[dict] = None,
    ) -> ChatSession:
        session = (
            db.query(ChatSession)
            .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
            .first()
        )
        if session is None:
            initial_meta = dict(metadata_updates) if isinstance(metadata_updates, dict) else {}
            session = ChatSession(
                user_id=user.id,
                session_id=session_id,
                metadata_json=initial_meta,
            )
            db.add(session)
            try:
                db.flush()
            except IntegrityError:
                db.rollback()
                session = (
                    db.query(ChatSession)
                    .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                    .first()
                )
                if session is None:
                    raise

        if isinstance(metadata_updates, dict) and metadata_updates:
            merged_meta = dict(session.metadata_json or {})
            merged_meta.update(metadata_updates)
            session.metadata_json = merged_meta

        return session

    def _invalidate_session_caches(self, user_id: str, session_id: str) -> None:
        cache_module.cache.delete(self._messages_cache_key(user_id, session_id))
        cache_module.cache.delete(self._sessions_cache_key(user_id))

    def append_turn(
        self,
        user_id: str,
        session_id: str,
        human_content: str,
        ai_content: str,
        *,
        human_timestamp: Optional[datetime] = None,
        ai_timestamp: Optional[datetime] = None,
        rag_trace: Optional[dict] = None,
        metadata_updates: Optional[dict] = None,
    ) -> list[dict]:
        """增量追加本轮 user + assistant 消息，完整保留历史消息时间戳与 rag_trace。"""
        db = database_module.SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return []

            session = self._get_or_create_session(
                db,
                user,
                session_id,
                metadata_updates=metadata_updates,
            )

            h_ts = human_timestamp or _utcnow_naive()
            a_ts = ai_timestamp or _utcnow_naive()
            if a_ts < h_ts:
                a_ts = h_ts

            human_row = ChatMessage(
                session_ref_id=session.id,
                message_type="human",
                content=str(human_content),
                timestamp=h_ts,
                rag_trace=None,
            )
            ai_row = ChatMessage(
                session_ref_id=session.id,
                message_type="ai",
                content=str(ai_content),
                timestamp=a_ts,
                rag_trace=rag_trace,
            )
            db.add(human_row)
            db.add(ai_row)
            meta = dict(session.metadata_json or {})
            if not (meta.get("title") or "").strip():
                meta["title"] = _derive_session_title(human_content, fallback=session_id)
                session.metadata_json = meta
            session.updated_at = a_ts
            db.commit()

            self._invalidate_session_caches(user_id, session_id)
            return [
                {
                    "id": human_row.id,
                    "type": "human",
                    "content": human_row.content,
                    "timestamp": human_row.timestamp.isoformat(),
                    "rag_trace": None,
                },
                {
                    "id": ai_row.id,
                    "type": "ai",
                    "content": ai_row.content,
                    "timestamp": ai_row.timestamp.isoformat(),
                    "rag_trace": ai_row.rag_trace,
                },
            ]
        finally:
            db.close()

    def update_session_metadata(
        self,
        user_id: str,
        session_id: str,
        metadata_updates: dict[str, Any],
    ) -> None:
        """合并更新会话元数据（例如滚动摘要），不触碰历史消息表。"""
        if not metadata_updates:
            return
        db = database_module.SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return
            merged_meta = dict(session.metadata_json or {})
            merged_meta.update(metadata_updates)
            session.metadata_json = merged_meta
            db.commit()
        finally:
            db.close()

    def load_model_context(self, user_id: str, session_id: str) -> tuple[list[dict], dict]:
        """加载用于 LLM 推理的未摘要历史消息及会话元数据（保留完整历史记录不删除）。"""
        db = database_module.SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return [], {}
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return [], {}

            metadata = dict(session.metadata_json or {})
            summarized_until_id = int(metadata.get("summarized_until_message_id") or 0)

            query = db.query(ChatMessage).filter(ChatMessage.session_ref_id == session.id)
            if summarized_until_id > 0:
                query = query.filter(ChatMessage.id > summarized_until_id)
            rows = query.order_by(ChatMessage.id.asc()).all()

            records = [
                {
                    "id": row.id,
                    "type": row.message_type,
                    "content": row.content,
                    "timestamp": row.timestamp.isoformat(),
                    "rag_trace": row.rag_trace,
                }
                for row in rows
            ]
            return records, metadata
        finally:
            db.close()

    def save(
        self,
        user_id: str,
        session_id: str,
        messages: list,
        metadata: dict = None,
        extra_message_data: list = None,
    ):
        """兼容旧调用方的覆盖保存方法；保留已有元数据并仅在明确传入时覆盖。"""
        db = database_module.SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return

            session = self._get_or_create_session(
                db,
                user,
                session_id,
                metadata_updates=metadata if isinstance(metadata, dict) else None,
            )

            db.query(ChatMessage).filter(ChatMessage.session_ref_id == session.id).delete(
                synchronize_session=False
            )

            now = _utcnow_naive()
            for idx, msg in enumerate(messages):
                rag_trace = None
                if extra_message_data and idx < len(extra_message_data):
                    extra = extra_message_data[idx] or {}
                    rag_trace = extra.get("rag_trace")

                db.add(
                    ChatMessage(
                        session_ref_id=session.id,
                        message_type=msg.type,
                        content=str(msg.content),
                        timestamp=now,
                        rag_trace=rag_trace,
                    )
                )

            session.updated_at = now
            db.commit()
            self._invalidate_session_caches(user_id, session_id)
        finally:
            db.close()

    def load(self, user_id: str, session_id: str) -> list:
        """加载对话全部消息为 LangChain 消息列表。"""
        records = self.get_session_messages(user_id, session_id)
        return self._to_langchain_messages(records)

    def list_sessions(self, user_id: str) -> list:
        """列出用户的所有会话 ID。"""
        return [item["session_id"] for item in self.list_session_infos(user_id)]

    def list_session_infos(self, user_id: str) -> list[dict]:
        """单条聚合 SQL 查询获取用户会话及消息数（消除 N+1 查询）。"""
        cached = cache_module.cache.get_json(self._sessions_cache_key(user_id))
        if cached is not None:
            return cached

        db = database_module.SessionLocal()
        try:
            rows = (
                db.query(
                    ChatSession.session_id,
                    ChatSession.updated_at,
                    ChatSession.metadata_json,
                    func.count(ChatMessage.id).label("message_count"),
                )
                .join(User, ChatSession.user_id == User.id)
                .outerjoin(ChatMessage, ChatMessage.session_ref_id == ChatSession.id)
                .filter(User.username == user_id)
                .group_by(ChatSession.id)
                .order_by(ChatSession.updated_at.desc())
                .all()
            )
            result = [
                {
                    "session_id": row.session_id,
                    "title": ((row.metadata_json or {}).get("title") or "").strip() or row.session_id,
                    "updated_at": row.updated_at.isoformat(),
                    "message_count": int(row.message_count or 0),
                }
                for row in rows
            ]
            cache_module.cache.set_json(self._sessions_cache_key(user_id), result)
            return result
        finally:
            db.close()

    def get_session_messages(self, user_id: str, session_id: str) -> list[dict]:
        cached = cache_module.cache.get_json(self._messages_cache_key(user_id, session_id))
        if cached is not None:
            return cached

        db = database_module.SessionLocal()
        try:
            rows = (
                db.query(ChatMessage)
                .join(ChatSession, ChatMessage.session_ref_id == ChatSession.id)
                .join(User, ChatSession.user_id == User.id)
                .filter(User.username == user_id, ChatSession.session_id == session_id)
                .order_by(ChatMessage.id.asc())
                .all()
            )
            result = [
                {
                    "type": row.message_type,
                    "content": row.content,
                    "timestamp": row.timestamp.isoformat(),
                    "rag_trace": row.rag_trace,
                }
                for row in rows
            ]
            cache_module.cache.set_json(self._messages_cache_key(user_id, session_id), result)
            return result
        finally:
            db.close()

    def rename_session(self, user_id: str, session_id: str, title: str) -> Optional[str]:
        """重命名指定用户的会话标题。"""
        clean_title = (title or "").strip()[:80]
        if not clean_title:
            raise ValueError("会话标题不能为空")
        db = database_module.SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return None
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return None
            meta = dict(session.metadata_json or {})
            meta["title"] = clean_title
            session.metadata_json = meta
            db.commit()
            self._invalidate_session_caches(user_id, session_id)
            return clean_title
        finally:
            db.close()

    def delete_session(self, user_id: str, session_id: str) -> bool:
        """删除指定用户的会话，返回是否删除成功。"""
        db = database_module.SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return False
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return False

            db.delete(session)
            db.commit()
            self._invalidate_session_caches(user_id, session_id)
            return True
        finally:
            db.close()

