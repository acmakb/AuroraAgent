"""P3 tests: Redis Semantic Cache, Multi-KB tenant isolation & RBAC, latency waterfall & token telemetry."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import AsyncIterator, Iterator, List

from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from agents import multi_agent as multi_agent_module
from agents import runtime as agent_module
from agents.checkpointer import SQLAlchemyCheckpointSaver
from db.models import User
from rag.document_loader import DocumentLoader
from services.kb_service import KnowledgeBaseService
from services.semantic_cache import SemanticCacheService
from services.telemetry import get_metrics_summary


class _FakeEmbedder:
    """Deterministic unit-vector embedder for exact vs semantic cosine similarity testing."""

    def __init__(self, mapping: dict[str, list[float]]):
        self.mapping = mapping
        self.calls: list[str] = []

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        self.calls.extend(texts)
        out = []
        for t in texts:
            out.append(self.mapping.get(t, [0.0, 0.0, 1.0]))
        return out


class _UsageStubLLM(BaseChatModel):
    reply_text: str = "热负荷门控权重为 0.55-0.75 [1]。"
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "usage_stub"

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply_text))])

    def _stream(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        self.call_count += 1
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=self.reply_text,
                usage_metadata={"input_tokens": 320, "output_tokens": 80, "total_tokens": 400},
            )
        )

    async def _astream(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
        for c in self._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
            yield c

    def with_structured_output(self, schema, **kwargs):
        class _Runnable:
            def invoke(self, _msgs):
                if schema.__name__ == "GroundednessAudit":
                    return schema(
                        supported=True,
                        groundedness_score=0.98,
                        unsupported_claims=[],
                        verdict="引用核验完全通过。",
                    )
                return schema(route="knowledge_base", web_mode="search", weather_location="", reason="kb")

        return _Runnable()


def test_semantic_cache_exact_semantic_isolation_and_invalidation(isolated_db):
    """Verify L1 exact hit, L2 cosine hit, KB isolation, unverified rejection, and KB invalidation."""
    embedder = _FakeEmbedder(
        {
            "热负荷的物理门控权重是多少？": [1.0, 0.0, 0.0],
            "论文里热负荷对温度的门控权重范围？": [0.98, 0.199, 0.0],  # cosine = 0.98 >= 0.90
            "完全无关的财务报表问题": [0.0, 1.0, 0.0],  # cosine = 0.0 < 0.90
        }
    )
    sc = SemanticCacheService(
        redis_cache=isolated_db["cache"],
        embedding_service=embedder,
        enabled=True,
        similarity_threshold=0.90,
        ttl_seconds=600,
    )

    verified_trace = {
        "route": "knowledge_base",
        "citations": [{"id": 1, "title": "ies_paper_cn.pdf"}],
        "verification": {"supported": True, "groundedness_score": 0.98},
    }
    unverified_trace = {
        "route": "knowledge_base",
        "verification": {"supported": False, "groundedness_score": 0.4},
    }

    # Unverified or non-KB responses must never be cached
    assert sc.store("热负荷的物理门控权重是多少？", "unverified", unverified_trace, kb_id="kb_a") is False
    assert sc.store("今天北京天气", "晴", {"route": "weather"}, kb_id="kb_a") is False

    # Store verified response under kb_a
    assert sc.store(
        "热负荷的物理门控权重是多少？",
        "热负荷权重为 0.55-0.75 [1]。",
        verified_trace,
        kb_id="kb_a",
        original_latency_ms=2500.0,
        original_tokens=400,
    ) is True

    # 1. L1 exact hit (ignoring punctuation/spaces) without calling embedder again!
    calls_before = len(embedder.calls)
    hit_exact = sc.lookup("热负荷的物理门控权重是多少", kb_id="kb_a")
    assert hit_exact is not None
    assert hit_exact["match_type"] == "exact"
    assert hit_exact["similarity"] == 1.0
    assert len(embedder.calls) == calls_before

    # 2. L2 semantic hit for paraphrased query in kb_a
    hit_sem = sc.lookup("论文里热负荷对温度的门控权重范围？", kb_id="kb_a")
    assert hit_sem is not None
    assert hit_sem["match_type"] == "semantic"
    assert hit_sem["similarity"] >= 0.97

    # 3. Unrelated query misses
    assert sc.lookup("完全无关的财务报表问题", kb_id="kb_a") is None

    # 4. Tenant isolation: kb_b must NOT hit kb_a's cache!
    assert sc.lookup("热负荷的物理门控权重是多少？", kb_id="kb_b") is None

    # 5. Volatile / coreference queries skip cache lookup cleanly
    assert sc.lookup("今天北京天气怎么样？", kb_id="kb_a") is None
    assert sc.lookup("它具体是什么意思？", kb_id="kb_a", history_message_count=2) is None

    # 6. KB invalidation purges kb_a completely
    sc.invalidate_kb("kb_a")
    assert sc.lookup("热负荷的物理门控权重是多少？", kb_id="kb_a") is None
    assert sc.lookup("论文里热负荷对温度的门控权重范围？", kb_id="kb_a") is None

    stats = sc.get_stats()
    assert stats["exact_hits"] == 1
    assert stats["semantic_hits"] == 1
    assert stats["invalidations"] == 1
    assert stats["saved_tokens"] == 800


def test_end_to_end_semantic_cache_hit_and_telemetry_waterfall(isolated_db, monkeypatch):
    """Cold KB turn populates telemetry + semantic cache; warm repeat serves 0-token cache hit & updates metrics."""
    from services import semantic_cache as semcache_module

    db = isolated_db["SessionLocal"]()
    db.add(User(username="perf_user", password_hash="x", role="user"))
    db.commit()
    db.close()

    embedder = _FakeEmbedder(
        {
            "这篇论文里热负荷的物理信息门控权重是多少？": [1.0, 0.0, 0.0],
            "论文中热负荷对温度的物理信息门控权重范围是多少？": [0.99, 0.141, 0.0],
        }
    )
    test_semcache = SemanticCacheService(
        redis_cache=isolated_db["cache"],
        embedding_service=embedder,
        enabled=True,
        similarity_threshold=0.90,
    )
    monkeypatch.setattr(agent_module, "semantic_cache", test_semcache)
    monkeypatch.setattr(semcache_module, "semantic_cache", test_semcache)
    monkeypatch.setattr(agent_module, "storage", isolated_db["storage"])

    rag_calls = []

    def _fake_rag(query: str, kb_id: str = "default") -> dict:
        rag_calls.append((query, kb_id))
        return {
            "docs": [
                {
                    "filename": "ies_paper_cn.pdf",
                    "kb_id": kb_id,
                    "page_number": 8,
                    "text": "热负荷：0.55-0.75（强依赖）",
                    "rerank_score": 0.96,
                    "rrf_rank": 1,
                    "chunk_id": "ies_paper_cn.pdf::p8::l3::0",
                }
            ],
            "rag_trace": {"tool_used": True, "tool_name": "search_knowledge_base"},
        }

    llm = _UsageStubLLM()
    orch = multi_agent_module.AuroraMultiAgentOrchestrator(
        llm=llm,
        router_llm=llm,
        verifier_llm=llm,
        checkpointer=SQLAlchemyCheckpointSaver(session_factory=isolated_db["SessionLocal"]),
        rag_runner=_fake_rag,
    )
    monkeypatch.setattr(agent_module, "agent", orch)

    async def _ask(query: str, session_id: str):
        events = []
        async for raw in agent_module.chat_with_agent_stream(
            query, user_id="perf_user", session_id=session_id, kb_id="default"
        ):
            line = raw.strip()
            if line.startswith("data: ") and line[6:] != "[DONE]":
                events.append(json.loads(line[6:]))
        return events

    # Turn 1: Cold miss -> executes full RAG + LLM + Self-RAG and records waterfall + stores cache
    ev_cold = asyncio.run(_ask("这篇论文里热负荷的物理信息门控权重是多少？", "sess_cold"))
    trace_cold = next(e["rag_trace"] for e in ev_cold if e.get("type") == "trace")
    assert trace_cold["cache_hit"] is False
    assert trace_cold["telemetry"]["total_tokens"] == 400
    assert "intent_router_ms" in trace_cold["telemetry"]["stage_timings_ms"]
    assert "specialist_exec_ms" in trace_cold["telemetry"]["stage_timings_ms"]
    assert "synthesize_ms" in trace_cold["telemetry"]["stage_timings_ms"]
    assert "citation_verify_ms" in trace_cold["telemetry"]["stage_timings_ms"]
    assert len(rag_calls) == 1
    assert llm.call_count == 1

    # Turn 2: Paraphrased warm query in new session -> Semantic Cache HIT, ZERO RAG/LLM calls!
    ev_warm = asyncio.run(_ask("论文中热负荷对温度的物理信息门控权重范围是多少？", "sess_warm"))
    trace_warm = next(e["rag_trace"] for e in ev_warm if e.get("type") == "trace")
    assert trace_warm["cache_hit"] is True
    assert trace_warm["cache_match_type"] == "semantic"
    assert trace_warm["cache_similarity"] >= 0.98
    assert trace_warm["telemetry"]["total_tokens"] == 0
    assert trace_warm["telemetry"]["estimated_cost_cny"] == 0.0
    assert len(rag_calls) == 1  # Still 1!
    assert llm.call_count == 1  # Still 1!

    # Verify aggregated metrics summary
    summary = get_metrics_summary(username="perf_user")
    assert summary["total_requests"] == 2
    assert summary["cache_hits"] == 1
    assert summary["semantic_hits"] == 1
    assert summary["cache_hit_rate"] == 0.5
    assert summary["total_tokens"] == 400
    assert summary["avg_groundedness_score"] == 0.98
    assert len(summary["recent_requests"]) == 2


def test_multi_kb_tenant_isolation_rbac_and_chunk_namespacing(isolated_db, monkeypatch):
    """Private KBs enforce tenant RBAC, cascade cleanup on delete, and namespace chunk IDs cleanly."""
    from api import deps as api_module
    import app as app_module
    from core.auth import get_current_user

    monkeypatch.setattr(app_module, "init_db", lambda: None)
    svc = KnowledgeBaseService()
    monkeypatch.setattr(api_module, "kb_service", svc)

    deleted_kbs = []
    invalidated_kbs = []

    class _FakeMilvus:
        def init_collection(self):
            return None

        def query(self, **kwargs):
            return []

        def delete_by_kb(self, kb_id):
            deleted_kbs.append(kb_id)
            return {"delete_count": 4}

    monkeypatch.setattr(api_module, "milvus_manager", _FakeMilvus())
    monkeypatch.setattr(api_module.parent_chunk_store, "delete_by_kb", lambda kb_id: 2)
    monkeypatch.setattr(api_module.semantic_cache, "invalidate_kb", lambda kb_id: invalidated_kbs.append(kb_id))

    # Chunk ID namespacing prevents collisions between two KBs with identical filenames
    cid_default = DocumentLoader._build_chunk_id("report.pdf", 0, 3, 0, kb_id="default")
    cid_fin = DocumentLoader._build_chunk_id("report.pdf", 0, 3, 0, kb_id="kb_fin")
    assert cid_default != cid_fin
    assert cid_fin.startswith("kb_fin::")

    current_actor = {"user": SimpleNamespace(username="alice", role="user")}
    test_app = app_module.create_app()
    test_app.dependency_overrides[get_current_user] = lambda: current_actor["user"]

    with TestClient(test_app) as client:
        # Alice creates a private KB (regular user always creates private KB)
        resp_create = client.post(
            "/kbs",
            json={"name": "Alice 私有研发库", "description": "仅 Alice 可见", "is_public": True},
        )
        assert resp_create.status_code == 200
        kb = resp_create.json()
        assert kb["is_public"] is False
        assert kb["owner_username"] == "alice"
        alice_kb_id = kb["kb_id"]

        # Bob cannot see Alice's private KB in /kbs and gets 403 when trying to chat against it
        current_actor["user"] = SimpleNamespace(username="bob", role="user")
        resp_bob_list = client.get("/kbs")
        assert resp_bob_list.status_code == 200
        bob_kb_ids = [item["kb_id"] for item in resp_bob_list.json()["knowledge_bases"]]
        assert "default" in bob_kb_ids
        assert alice_kb_id not in bob_kb_ids

        resp_bob_chat = client.post(
            "/chat",
            json={"message": "hello", "session_id": "s1", "kb_id": alice_kb_id},
        )
        assert resp_bob_chat.status_code == 403

        # Cannot delete default KB
        current_actor["user"] = SimpleNamespace(username="admin", role="admin")
        assert client.delete("/kbs/default").status_code == 400

        # Deleting Alice's custom KB cascades Milvus + PG + Semantic Cache
        resp_del = client.delete(f"/kbs/{alice_kb_id}")
        assert resp_del.status_code == 200
        assert resp_del.json()["chunks_deleted"] == 4
        assert deleted_kbs == [alice_kb_id]
        assert invalidated_kbs == [alice_kb_id]

        # /metrics/summary endpoint returns valid schema
        resp_metrics = client.get("/metrics/summary")
        assert resp_metrics.status_code == 200
        assert "cache_hit_rate" in resp_metrics.json()
        assert "feedback_up" in resp_metrics.json()


def test_frontend_ux_hooks_session_rename_feedback_and_private_kb_md_upload(
    isolated_db, monkeypatch, tmp_path
):
    """Verify auto session titles + PATCH rename, POST /feedback metrics, and private KB Markdown upload RBAC."""
    from api import deps as api_module
    import app as app_module
    from core.auth import get_current_user

    db = isolated_db["SessionLocal"]()
    db.add(User(username="alice", password_hash="x", role="user"))
    db.commit()
    db.close()

    monkeypatch.setattr(app_module, "init_db", lambda: None)
    monkeypatch.setattr(api_module, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(api_module, "storage", isolated_db["storage"])

    # Create a session via append_turn -> auto-derives clean title
    isolated_db["storage"].append_turn(
        "alice",
        "sess_ux_1",
        "如何优化 Milvus 2.5 混合检索的召回率？",
        "建议结合原生 BM25 与 Cross-Encoder 精排。",
    )
    sessions = isolated_db["storage"].list_session_infos("alice")
    assert len(sessions) == 1
    assert "Milvus 2.5" in sessions[0]["title"]

    # Seed one RequestTelemetry row to test /feedback
    from services.telemetry import build_telemetry_payload, record_request_telemetry

    tel = build_telemetry_payload(request_id="req_fb_001", kb_id="default", total_latency_ms=120.0)
    record_request_telemetry(
        username="alice",
        session_id="sess_ux_1",
        query_preview="测试反馈",
        telemetry=tel,
    )

    # Stub ingestion service so upload succeeds fast without live Milvus
    monkeypatch.setattr(
        api_module.ingestion_service,
        "enqueue_ingestion",
        lambda path, fname, **kw: {
            "job_id": "job_md_1",
            "status": "queued",
            "file_hash": "a" * 64,
            "contextual_enabled": True,
        },
    )

    test_app = app_module.create_app()
    test_app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(username="alice", role="user")

    with TestClient(test_app) as client:
        # 1. PATCH /sessions/{id} renames session
        r_ren = client.patch("/sessions/sess_ux_1", json={"title": "Milvus 调优笔记"})
        assert r_ren.status_code == 200
        assert r_ren.json()["title"] == "Milvus 调优笔记"
        r_list = client.get("/sessions")
        assert r_list.json()["sessions"][0]["title"] == "Milvus 调优笔记"

        # 2. POST /feedback updates telemetry & satisfaction_rate
        r_fb = client.post("/feedback", json={"request_id": "req_fb_001", "rating": 1, "comment": "很清晰"})
        assert r_fb.status_code == 200
        r_m = client.get("/metrics/summary")
        assert r_m.json()["feedback_up"] == 1
        assert r_m.json()["satisfaction_rate"] == 1.0

        # 3. Private KB RBAC: Alice CANNOT upload to default KB (403), CAN upload .md to her own private KB (200)
        r_forbid = client.post(
            "/documents/upload?kb_id=default",
            files={"file": ("notes.md", b"# Hello Markdown", "text/markdown")},
        )
        assert r_forbid.status_code == 403

        kb = client.post("/kbs", json={"name": "Alice 笔记库"}).json()
        r_ok = client.post(
            f"/documents/upload?kb_id={kb['kb_id']}",
            files={"file": ("notes.md", b"# Hello Markdown\n\nContent.", "text/markdown")},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["kb_id"] == kb["kb_id"]

    # 4. DocumentLoader cleanly parses Markdown files into L1/L2/L3 chunks
    md_file = tmp_path / "sample.md"
    md_file.write_text("# 标题\n\n这是 Markdown 知识库测试正文。", encoding="utf-8")
    chunks = DocumentLoader().load_document(str(md_file), "sample.md", kb_id="kb_md")
    assert len(chunks) >= 3
    assert chunks[0]["file_type"] == "Markdown"
    assert chunks[0]["kb_id"] == "kb_md"
