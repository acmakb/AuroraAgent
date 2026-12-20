"""Agent orchestration, streaming execution, and incremental conversation storage."""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError

from cache import cache
from chat_attachments import build_chat_user_payload, compact_historical_attachment_message
from checkpointer import SQLAlchemyCheckpointSaver
from database import SessionLocal
from models import ChatMessage, ChatSession, User
from multi_agent import AuroraMultiAgentOrchestrator
from semantic_cache import semantic_cache
from telemetry import build_telemetry_payload, estimate_tokens, record_request_telemetry
from tools import (
    TurnExecutionContext,
    bind_turn_context,
    turn_execution_context,
)

load_dotenv()

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")

MAX_UNSUMMARIZED_MESSAGES = int(os.getenv("MAX_UNSUMMARIZED_MESSAGES", "50"))
SUMMARY_BATCH_SIZE = int(os.getenv("SUMMARY_BATCH_SIZE", "40"))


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
        cache.delete(self._messages_cache_key(user_id, session_id))
        cache.delete(self._sessions_cache_key(user_id))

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
        db = SessionLocal()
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
        db = SessionLocal()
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
        db = SessionLocal()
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
        db = SessionLocal()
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
        cached = cache.get_json(self._sessions_cache_key(user_id))
        if cached is not None:
            return cached

        db = SessionLocal()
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
            cache.set_json(self._sessions_cache_key(user_id), result)
            return result
        finally:
            db.close()

    def get_session_messages(self, user_id: str, session_id: str) -> list[dict]:
        cached = cache.get_json(self._messages_cache_key(user_id, session_id))
        if cached is not None:
            return cached

        db = SessionLocal()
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
            cache.set_json(self._messages_cache_key(user_id, session_id), result)
            return result
        finally:
            db.close()

    def rename_session(self, user_id: str, session_id: str, title: str) -> Optional[str]:
        """重命名指定用户的会话标题。"""
        clean_title = (title or "").strip()[:80]
        if not clean_title:
            raise ValueError("会话标题不能为空")
        db = SessionLocal()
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
        db = SessionLocal()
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


def create_agent_instance():
    llm = init_chat_model(
        model=MODEL,
        model_provider="openai",
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.3,
        stream_usage=True,
    )
    router_llm = init_chat_model(
        model=os.getenv("GRADE_MODEL") or MODEL,
        model_provider="openai",
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.0,
        stream_usage=True,
    )
    orchestrator = AuroraMultiAgentOrchestrator(
        llm=llm,
        router_llm=router_llm,
        verifier_llm=router_llm,
        checkpointer=SQLAlchemyCheckpointSaver(),
    )
    return orchestrator, llm


agent, model = create_agent_instance()

storage = ConversationStorage()


def summarize_old_messages(llm, messages: list) -> str:
    """将旧消息总结为摘要。"""
    old_conversation = "\n".join(
        [
            f"{'系统摘要' if msg.type == 'system' else ('用户' if msg.type == 'human' else 'AI')}: {msg.content}"
            for msg in messages
        ]
    )

    summary_prompt = f"""请总结以下对话的关键信息：

{old_conversation}
总结（包含用户信息、重要事实、待办事项）："""

    summary = llm.invoke(summary_prompt).content
    return str(summary or "").strip()


def _prepare_model_history(
    user_id: str,
    session_id: str,
    current_query: str = "",
) -> tuple[list, Optional[dict[str, Any]]]:
    """构建送入模型的历史消息，超长会话无损滚动摘要，并对历史附件执行动态上下文裁剪。"""
    unsummarized_records, metadata = storage.load_model_context(user_id, session_id)
    prior_summary = (metadata.get("summary") or "").strip()
    metadata_updates: Optional[dict[str, Any]] = None

    if len(unsummarized_records) > MAX_UNSUMMARIZED_MESSAGES:
        batch_size = min(SUMMARY_BATCH_SIZE, len(unsummarized_records) - 1)
        to_summarize = unsummarized_records[:batch_size]
        remaining = unsummarized_records[batch_size:]

        summary_inputs = []
        if prior_summary:
            summary_inputs.append(SystemMessage(content=f"之前的对话摘要：\n{prior_summary}"))
        compacted_for_summary = [
            (
                {**rec, "content": compact_historical_attachment_message(rec.get("content", ""), "")}
                if rec.get("type") == "human"
                else rec
            )
            for rec in to_summarize
        ]
        summary_inputs.extend(storage._to_langchain_messages(compacted_for_summary))

        new_summary = summarize_old_messages(model, summary_inputs)
        last_summarized_id = int(to_summarize[-1]["id"])
        metadata_updates = {
            "summary": new_summary,
            "summarized_until_message_id": last_summarized_id,
        }
        storage.update_session_metadata(user_id, session_id, metadata_updates)
        prior_summary = new_summary
        unsummarized_records = remaining

    # Dynamic Context Engineering: prune/retrieve historical attachments against current_query
    compacted_records = [
        (
            {
                **rec,
                "content": compact_historical_attachment_message(
                    rec.get("content", ""),
                    current_query,
                ),
            }
            if rec.get("type") == "human"
            else rec
        )
        for rec in unsummarized_records
    ]

    history_messages = []
    if prior_summary:
        history_messages.append(SystemMessage(content=f"之前的对话摘要：\n{prior_summary}"))
    history_messages.extend(storage._to_langchain_messages(compacted_records))
    return history_messages, metadata_updates


def _build_turn_payload(
    *,
    model_messages: list,
    user_text: str,
    stored_user_text: str,
    human_ts: datetime,
    user_id: str,
    session_id: str,
    kb_id: str = "default",
    attachments: list[dict] | None = None,
    require_approval: bool = False,
    deep_research: bool = False,
) -> tuple[dict[str, Any], str]:
    thread_id = AuroraMultiAgentOrchestrator.build_thread_id(user_id, session_id)
    resolved_kb = (kb_id or "default").strip() or "default"
    payload: dict[str, Any] = {
        "messages": model_messages,
        "user_query": (user_text or "").strip(),
        "stored_user_text": stored_user_text,
        "human_timestamp": human_ts.isoformat(),
        "user_id": user_id,
        "session_id": session_id,
        "kb_id": resolved_kb,
        "thread_id": thread_id,
        "has_attachments": bool(attachments),
        "attachments_info": list(attachments or []),
        "require_approval": bool(require_approval),
        "deep_research": bool(deep_research),
        # Explicitly reset per-turn fields so reused session threads never leak prior turn artifacts
        "route": "",
        "route_reason": "",
        "web_mode": "search",
        "target_url": "",
        "weather_location": "",
        "hitl_triggered": False,
        "hitl_approved": None,
        "hitl_note": "",
        "research_round": 0,
        "research_strategy": "",
        "research_plan": [],
        "pending_tasks": [],
        "reflection_notes": [],
        "evidence_text": "",
        "citations": [],
        "rag_trace": {},
        "stage_timings_ms": {},
        "usage_tokens": {},
        "final_answer": "",
        "verification": None,
    }
    return payload, thread_id


def _finalize_turn_telemetry(
    *,
    rag_trace: Optional[dict],
    kb_id: str,
    model_user_text: str,
    response_text: str,
    cache_lookup_ms: float,
    ttft_ms: Optional[float],
    total_latency_ms: float,
) -> tuple[dict, dict]:
    trace = dict(rag_trace or {})
    stage_timings = dict(trace.get("stage_timings_ms") or {})
    stage_timings["cache_lookup_ms"] = round(float(cache_lookup_ms), 2)

    usage = trace.get("usage_tokens") or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    if input_tokens <= 0:
        chunks_chars = sum(len(str(c.get("excerpt") or "")) for c in (trace.get("citations") or []))
        input_tokens = estimate_tokens(model_user_text) + max(0, int(chunks_chars * 0.8))
    if output_tokens <= 0:
        output_tokens = estimate_tokens(response_text)

    verification = trace.get("verification") if isinstance(trace.get("verification"), dict) else None
    groundedness = verification.get("groundedness_score") if verification else None
    route = str(trace.get("route") or trace.get("tool_name") or "direct_chat")

    telemetry = build_telemetry_payload(
        kb_id=kb_id,
        route=route,
        cache_hit=False,
        cache_match_type="miss",
        cache_similarity=None,
        stage_timings_ms=stage_timings,
        ttft_ms=ttft_ms,
        total_latency_ms=total_latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        groundedness_score=groundedness,
        mcp_used=bool(trace.get("mcp_used")),
        hitl_triggered=bool(trace.get("hitl_triggered")),
    )
    trace["kb_id"] = kb_id
    trace["cache_hit"] = False
    trace["cache_match_type"] = "miss"
    trace["stage_timings_ms"] = telemetry["stage_timings_ms"]
    trace["telemetry"] = telemetry
    return trace, telemetry


def chat_with_agent(
    user_text: str,
    user_id: str = "default_user",
    session_id: str = "default_session",
    attachments: list[dict] | None = None,
    require_approval: bool = False,
    kb_id: str = "default",
    deep_research: bool = False,
):
    """使用显式 LangGraph Multi-Agent 处理用户消息（含 Redis 语义缓存 + 并行深度研究 + 全链路遥测 + 增量落库）。"""
    t_turn_start = time.perf_counter()
    human_ts = _utcnow_naive()
    resolved_kb = (kb_id or "default").strip() or "default"
    history_messages, metadata_updates = _prepare_model_history(user_id, session_id, current_query=user_text)
    model_user_text, stored_user_text = build_chat_user_payload(user_text, attachments)

    # 1. Semantic Cache Lookup (skip when explicit Deep Research is requested so live cross-source synthesis runs fresh)
    t_cache = time.perf_counter()
    cached_hit = (
        None
        if deep_research
        else semantic_cache.lookup(
            user_text,
            kb_id=resolved_kb,
            has_attachments=bool(attachments),
            require_approval=require_approval,
            history_message_count=len(history_messages),
        )
    )
    cache_lookup_ms = (time.perf_counter() - t_cache) * 1000.0

    if cached_hit is not None:
        total_ms = (time.perf_counter() - t_turn_start) * 1000.0
        cached_trace = dict(cached_hit.get("rag_trace") or {})
        verification = cached_trace.get("verification") if isinstance(cached_trace.get("verification"), dict) else None
        telemetry = build_telemetry_payload(
            kb_id=resolved_kb,
            route=str(cached_trace.get("route") or "knowledge_base"),
            cache_hit=True,
            cache_match_type=str(cached_hit.get("match_type") or "semantic"),
            cache_similarity=cached_hit.get("similarity"),
            stage_timings_ms={"cache_lookup_ms": round(cache_lookup_ms, 2)},
            ttft_ms=round(cache_lookup_ms, 2),
            total_latency_ms=total_ms,
            input_tokens=0,
            output_tokens=0,
            groundedness_score=verification.get("groundedness_score") if verification else None,
            mcp_used=False,
            hitl_triggered=False,
        )
        cached_trace.update(
            {
                "kb_id": resolved_kb,
                "cache_hit": True,
                "cache_match_type": telemetry["cache_match_type"],
                "cache_similarity": telemetry["cache_similarity"],
                "cache_matched_query": cached_hit.get("matched_query"),
                "stage_timings_ms": telemetry["stage_timings_ms"],
                "telemetry": telemetry,
            }
        )
        ai_ts = _utcnow_naive()
        storage.append_turn(
            user_id,
            session_id,
            human_content=stored_user_text,
            ai_content=cached_hit["response"],
            human_timestamp=human_ts,
            ai_timestamp=ai_ts,
            rag_trace=cached_trace,
            metadata_updates=metadata_updates,
        )
        record_request_telemetry(
            username=user_id,
            session_id=session_id,
            query_preview=user_text,
            telemetry=telemetry,
        )
        return {
            "response": cached_hit["response"],
            "rag_trace": cached_trace,
        }

    model_messages = list(history_messages)
    model_messages.append(HumanMessage(content=model_user_text))
    payload, thread_id = _build_turn_payload(
        model_messages=model_messages,
        user_text=user_text,
        stored_user_text=stored_user_text,
        human_ts=human_ts,
        user_id=user_id,
        session_id=session_id,
        kb_id=resolved_kb,
        attachments=attachments,
        require_approval=require_approval,
        deep_research=deep_research,
    )

    with turn_execution_context() as turn_ctx:
        result = agent.invoke(
            payload,
            config={"recursion_limit": 12, "configurable": {"thread_id": thread_id}},
        )
        rag_trace = turn_ctx.get_rag_trace(clear=True)
        if not rag_trace and isinstance(result, dict):
            rag_trace = result.get("rag_trace")

    if isinstance(result, dict) and result.get("__interrupt__"):
        pending = (
            agent.get_pending_interrupt(thread_id)
            if hasattr(agent, "get_pending_interrupt")
            else {"type": "hitl_approval", "thread_id": thread_id}
        )
        return {
            "response": "",
            "rag_trace": rag_trace,
            "hitl_interrupt": pending,
        }

    response_content = ""
    if isinstance(result, dict):
        if "output" in result:
            response_content = result["output"]
        elif "messages" in result and result["messages"]:
            msg = result["messages"][-1]
            response_content = getattr(msg, "content", str(msg))
        else:
            response_content = str(result)
    elif hasattr(result, "content"):
        response_content = result.content
    else:
        response_content = str(result)

    total_ms = (time.perf_counter() - t_turn_start) * 1000.0
    final_trace, telemetry = _finalize_turn_telemetry(
        rag_trace=rag_trace,
        kb_id=resolved_kb,
        model_user_text=model_user_text,
        response_text=response_content,
        cache_lookup_ms=cache_lookup_ms,
        ttft_ms=None,
        total_latency_ms=total_ms,
    )

    ai_ts = _utcnow_naive()
    storage.append_turn(
        user_id,
        session_id,
        human_content=stored_user_text,
        ai_content=response_content,
        human_timestamp=human_ts,
        ai_timestamp=ai_ts,
        rag_trace=final_trace,
        metadata_updates=metadata_updates,
    )
    record_request_telemetry(
        username=user_id,
        session_id=session_id,
        query_preview=user_text,
        telemetry=telemetry,
    )
    semantic_cache.store(
        user_text,
        response_content,
        final_trace,
        kb_id=resolved_kb,
        original_latency_ms=total_ms,
        original_tokens=telemetry["total_tokens"],
    )

    return {
        "response": response_content,
        "rag_trace": final_trace,
    }


def _extract_chunk_text(msg: Any) -> str:
    content = ""
    if isinstance(msg.content, str):
        content = msg.content
    elif isinstance(msg.content, list):
        for block in msg.content:
            if isinstance(block, str):
                content += block
            elif isinstance(block, dict) and block.get("type") == "text":
                content += block.get("text", "")
    return content


async def chat_with_agent_stream(
    user_text: str,
    user_id: str = "default_user",
    session_id: str = "default_session",
    attachments: list[dict] | None = None,
    require_approval: bool = False,
    kb_id: str = "default",
    deep_research: bool = False,
):
    """使用显式 LangGraph Multi-Agent 流式返回响应，集成 Redis 语义缓存、并行深度研究、HITL 审批与全链路耗时遥测。"""
    t_turn_start = time.perf_counter()
    human_ts = _utcnow_naive()
    resolved_kb = (kb_id or "default").strip() or "default"
    history_messages, metadata_updates = await asyncio.to_thread(
        _prepare_model_history, user_id, session_id, user_text
    )
    model_user_text, stored_user_text = build_chat_user_payload(user_text, attachments)

    # 1. Fast Redis Semantic Cache lookup before invoking Multi-Agent graph
    t_cache = time.perf_counter()
    cached_hit = (
        None
        if deep_research
        else await asyncio.to_thread(
            semantic_cache.lookup,
            user_text,
            kb_id=resolved_kb,
            has_attachments=bool(attachments),
            require_approval=require_approval,
            history_message_count=len(history_messages),
        )
    )
    cache_lookup_ms = (time.perf_counter() - t_cache) * 1000.0

    if cached_hit is not None:
        match_label = (
            "精确匹配"
            if cached_hit.get("match_type") == "exact"
            else f"语义相似度 {cached_hit.get('similarity', 1.0):.3f}"
        )
        step = {
            "icon": "⚡",
            "label": "Redis 语义缓存命中",
            "detail": f"{match_label} · 耗时 {cache_lookup_ms:.1f}ms（跳过检索与 LLM 推理）",
        }
        yield f"data: {json.dumps({'type': 'rag_step', 'step': step}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'type': 'content', 'content': cached_hit['response']}, ensure_ascii=False)}\n\n"

        total_ms = (time.perf_counter() - t_turn_start) * 1000.0
        cached_trace = dict(cached_hit.get("rag_trace") or {})
        verification = cached_trace.get("verification") if isinstance(cached_trace.get("verification"), dict) else None
        telemetry = build_telemetry_payload(
            kb_id=resolved_kb,
            route=str(cached_trace.get("route") or "knowledge_base"),
            cache_hit=True,
            cache_match_type=str(cached_hit.get("match_type") or "semantic"),
            cache_similarity=cached_hit.get("similarity"),
            stage_timings_ms={"cache_lookup_ms": round(cache_lookup_ms, 2)},
            ttft_ms=round(cache_lookup_ms, 2),
            total_latency_ms=total_ms,
            input_tokens=0,
            output_tokens=0,
            groundedness_score=verification.get("groundedness_score") if verification else None,
            mcp_used=False,
            hitl_triggered=False,
        )
        cached_trace.update(
            {
                "kb_id": resolved_kb,
                "cache_hit": True,
                "cache_match_type": telemetry["cache_match_type"],
                "cache_similarity": telemetry["cache_similarity"],
                "cache_matched_query": cached_hit.get("matched_query"),
                "stage_timings_ms": telemetry["stage_timings_ms"],
                "telemetry": telemetry,
                "tool_steps": [step],
            }
        )
        yield f"data: {json.dumps({'type': 'trace', 'rag_trace': cached_trace}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

        ai_ts = _utcnow_naive()
        await asyncio.to_thread(
            storage.append_turn,
            user_id,
            session_id,
            stored_user_text,
            cached_hit["response"],
            human_timestamp=human_ts,
            ai_timestamp=ai_ts,
            rag_trace=cached_trace,
            metadata_updates=metadata_updates,
        )
        await asyncio.to_thread(
            record_request_telemetry,
            username=user_id,
            session_id=session_id,
            query_preview=user_text,
            telemetry=telemetry,
        )
        return

    model_messages = list(history_messages)
    model_messages.append(HumanMessage(content=model_user_text))
    payload, thread_id = _build_turn_payload(
        model_messages=model_messages,
        user_text=user_text,
        stored_user_text=stored_user_text,
        human_ts=human_ts,
        user_id=user_id,
        session_id=session_id,
        kb_id=resolved_kb,
        attachments=attachments,
        require_approval=require_approval,
        deep_research=deep_research,
    )

    output_queue: asyncio.Queue = asyncio.Queue()

    class _RagStepProxy:
        """代理对象：将 emit_rag_step 的原始 step dict 包装后放入当前请求的统一输出队列。"""

        def put_nowait(self, step):
            output_queue.put_nowait({"type": "rag_step", "step": step})

    full_response = ""
    worker_failed = False
    ttft_ms: Optional[float] = None
    loop = asyncio.get_running_loop()
    turn_ctx = TurnExecutionContext(step_queue=_RagStepProxy(), event_loop=loop)

    async def _agent_worker():
        """后台任务：运行 Multi-Agent 并将最终合成 chunk 推入当前请求的输出队列。"""
        nonlocal full_response, worker_failed, ttft_ms
        try:
            async for msg, _metadata in agent.astream(
                payload,
                stream_mode="messages",
                config={"recursion_limit": 12, "configurable": {"thread_id": thread_id}},
            ):
                if not isinstance(msg, AIMessageChunk):
                    continue
                if getattr(msg, "tool_call_chunks", None):
                    continue

                content = _extract_chunk_text(msg)
                if content:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_turn_start) * 1000.0
                    full_response += content
                    await output_queue.put({"type": "content", "content": content})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            worker_failed = True
            await output_queue.put({"type": "error", "content": str(exc)})
        finally:
            await output_queue.put(None)

    worker_context = contextvars.copy_context()
    worker_context.run(bind_turn_context, turn_ctx)
    agent_task = asyncio.create_task(_agent_worker(), context=worker_context)

    try:
        while True:
            event = await output_queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    except (GeneratorExit, asyncio.CancelledError):
        agent_task.cancel()
        try:
            await agent_task
        except asyncio.CancelledError:
            pass
        raise
    finally:
        turn_ctx.detach_step_queue()
        if not agent_task.done():
            agent_task.cancel()

    rag_trace = turn_ctx.get_rag_trace(clear=True)

    # Check if LangGraph paused at a Human-in-the-Loop interrupt() saved to PostgreSQL Checkpoint
    pending_interrupt = None
    if not worker_failed and hasattr(agent, "aget_pending_interrupt"):
        try:
            pending_interrupt = await agent.aget_pending_interrupt(thread_id)
        except Exception:
            pending_interrupt = None

    if pending_interrupt is not None:
        yield f"data: {json.dumps({'type': 'hitl_interrupt', 'interrupt': pending_interrupt, 'thread_id': thread_id}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        return

    total_ms = (time.perf_counter() - t_turn_start) * 1000.0
    final_trace: Optional[dict] = None
    telemetry: Optional[dict] = None

    if not worker_failed or full_response:
        enriched_trace, telemetry = _finalize_turn_telemetry(
            rag_trace=rag_trace,
            kb_id=resolved_kb,
            model_user_text=model_user_text,
            response_text=full_response,
            cache_lookup_ms=cache_lookup_ms,
            ttft_ms=ttft_ms,
            total_latency_ms=total_ms,
        )
        final_trace = enriched_trace
    else:
        final_trace = rag_trace

    if final_trace:
        yield f"data: {json.dumps({'type': 'trace', 'rag_trace': final_trace}, ensure_ascii=False)}\n\n"

    yield "data: [DONE]\n\n"

    if not worker_failed or full_response:
        ai_ts = _utcnow_naive()
        await asyncio.to_thread(
            storage.append_turn,
            user_id,
            session_id,
            stored_user_text,
            full_response,
            human_timestamp=human_ts,
            ai_timestamp=ai_ts,
            rag_trace=final_trace,
            metadata_updates=metadata_updates,
        )
        if telemetry is not None:
            await asyncio.to_thread(
                record_request_telemetry,
                username=user_id,
                session_id=session_id,
                query_preview=user_text,
                telemetry=telemetry,
            )
            await asyncio.to_thread(
                semantic_cache.store,
                user_text,
                full_response,
                final_trace,
                kb_id=resolved_kb,
                original_latency_ms=total_ms,
                original_tokens=telemetry["total_tokens"],
            )


async def resume_agent_stream(
    user_id: str,
    session_id: str,
    *,
    approved: bool,
    note: str = "",
):
    """从 PostgreSQL Checkpoint 恢复暂停的 HITL Multi-Agent 线程并继续流式输出。"""
    thread_id = AuroraMultiAgentOrchestrator.build_thread_id(user_id, session_id)
    if not hasattr(agent, "aget_pending_interrupt") or not hasattr(agent, "astream_resume"):
        yield f"data: {json.dumps({'type': 'error', 'content': '当前 Agent 实例不支持 HITL 恢复'}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        return

    pending = await agent.aget_pending_interrupt(thread_id)
    if pending is None:
        yield f"data: {json.dumps({'type': 'error', 'content': '当前会话没有待审批的中断任务'}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        return

    saved_state = await agent.aget_thread_values(thread_id)
    stored_user_text = str(saved_state.get("stored_user_text") or saved_state.get("user_query") or "")
    raw_human_ts = saved_state.get("human_timestamp")
    try:
        human_ts = datetime.fromisoformat(raw_human_ts) if raw_human_ts else _utcnow_naive()
    except ValueError:
        human_ts = _utcnow_naive()

    output_queue: asyncio.Queue = asyncio.Queue()

    class _RagStepProxy:
        def put_nowait(self, step):
            output_queue.put_nowait({"type": "rag_step", "step": step})

    full_response = ""
    worker_failed = False
    loop = asyncio.get_running_loop()
    turn_ctx = TurnExecutionContext(step_queue=_RagStepProxy(), event_loop=loop)

    async def _resume_worker():
        nonlocal full_response, worker_failed
        try:
            async for msg, _metadata in agent.astream_resume(
                thread_id,
                {"approved": bool(approved), "note": (note or "").strip()},
                config={"recursion_limit": 12},
            ):
                if not isinstance(msg, AIMessageChunk):
                    continue
                if getattr(msg, "tool_call_chunks", None):
                    continue
                content = _extract_chunk_text(msg)
                if content:
                    full_response += content
                    await output_queue.put({"type": "content", "content": content})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            worker_failed = True
            await output_queue.put({"type": "error", "content": str(exc)})
        finally:
            await output_queue.put(None)

    worker_context = contextvars.copy_context()
    worker_context.run(bind_turn_context, turn_ctx)
    resume_task = asyncio.create_task(_resume_worker(), context=worker_context)

    try:
        while True:
            event = await output_queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    except (GeneratorExit, asyncio.CancelledError):
        resume_task.cancel()
        try:
            await resume_task
        except asyncio.CancelledError:
            pass
        raise
    finally:
        turn_ctx.detach_step_queue()
        if not resume_task.done():
            resume_task.cancel()

    rag_trace = turn_ctx.get_rag_trace(clear=True)
    if rag_trace:
        yield f"data: {json.dumps({'type': 'trace', 'rag_trace': rag_trace}, ensure_ascii=False)}\n\n"

    yield "data: [DONE]\n\n"

    if not worker_failed or full_response:
        ai_ts = _utcnow_naive()
        await asyncio.to_thread(
            storage.append_turn,
            user_id,
            session_id,
            stored_user_text,
            full_response,
            human_timestamp=human_ts,
            ai_timestamp=ai_ts,
            rag_trace=rag_trace,
        )
