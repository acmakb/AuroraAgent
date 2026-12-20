"""P4 tests: LangGraph Send Parallel Deep Research + Reflection loop, /healthz & /readyz, rate limiting, multi-worker Redis stats, and zombie job recovery."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import AsyncIterator, Iterator, List

from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from agents import multi_agent as multi_agent_module
from agents.checkpointer import SQLAlchemyCheckpointSaver
from core.rate_limit import SlidingWindowRateLimiter
from db.models import IngestionJob
from rag import ingestion as ingestion_module
from services.semantic_cache import SemanticCacheService


class _DeepResearchStubLLM(BaseChatModel):
    """Deterministic LLM stub driving Planner -> Reflection (Round 2) -> Synthesize -> Self-RAG."""

    reflect_calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "deep_research_stub"

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="本地论文采用 8/16/24 多尺度 patch [1]，而公网基线 PatchTST 采用单尺度 patch [2]，补检结果显示消融增益显著 [3]。"
                    )
                )
            ]
        )

    def _stream(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="本地论文采用 8/16/24 多尺度 patch [1]，而公网基线 PatchTST 采用单尺度 patch [2]，补检结果显示消融增益显著 [3]。",
                usage_metadata={"input_tokens": 520, "output_tokens": 96, "total_tokens": 616},
            )
        )

    async def _astream(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
        for chunk in self._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
            yield chunk

    def with_structured_output(self, schema, **kwargs):
        llm_ref = self

        class _Runnable:
            def invoke(self, _msgs):
                name = schema.__name__
                if name == "ResearchPlan":
                    return schema(
                        strategy_summary="并行检索本地论文多尺度架构与公网 SOTA 基线模型进行跨源对比。",
                        tasks=[
                            multi_agent_module.ResearchSubTask(
                                task_id="T1",
                                source="kb",
                                query="ST-Decoupled IES-Former 多尺度 patch 大小",
                                rationale="检索本地论文核心配置",
                            ),
                            multi_agent_module.ResearchSubTask(
                                task_id="T2",
                                source="web",
                                query="PatchTST iTransformer multi-scale time series forecasting 2026",
                                rationale="检索公网 SOTA 基线",
                            ),
                        ],
                    )
                if name == "ReflectionDecision":
                    llm_ref.reflect_calls += 1
                    if llm_ref.reflect_calls == 1:
                        return schema(
                            sufficient=False,
                            coverage_score=0.65,
                            gap_summary="尚缺本地论文消融实验量化对比指标，需要补充一轮本地检索。",
                            followup_tasks=[
                                multi_agent_module.ResearchSubTask(
                                    task_id="R2_T1",
                                    source="kb",
                                    query="消融实验 MAE 提升幅度",
                                    rationale="补齐消融量化证据",
                                )
                            ],
                        )
                    return schema(
                        sufficient=True,
                        coverage_score=0.95,
                        gap_summary="跨源证据已覆盖全部对比维度。",
                        followup_tasks=[],
                    )
                if name == "GroundednessAudit":
                    return schema(
                        supported=True,
                        groundedness_score=0.97,
                        unsupported_claims=[],
                        verdict="跨源引用核验全部通过。",
                    )
                return schema(route="deep_research", web_mode="search", weather_location="", reason="cross-source")

        return _Runnable()


def test_parallel_deep_research_send_fanout_and_two_round_reflection(isolated_db):
    """Verify LangGraph Send executes KB + Web concurrently, runs Round 2 Reflection, and resets cleanly across turns."""
    kb_calls: list[str] = []
    web_calls: list[str] = []
    r1_windows: dict[str, tuple[float, float]] = {}

    def _slow_kb(query: str, kb_id: str = "default") -> dict:
        t_in = time.perf_counter()
        kb_calls.append(query)
        time.sleep(0.18)
        t_out = time.perf_counter()
        if "消融" not in query and "kb" not in r1_windows:
            r1_windows["kb"] = (t_in, t_out)
        if "消融" in query:
            return {
                "docs": [
                    {
                        "filename": "ies_paper_cn.pdf",
                        "page_number": 7,
                        "text": "移除多尺度模块导致电负荷 MAE 上升 6.4%。",
                        "chunk_id": "ies::p7::l2::1",
                        "rerank_score": 0.96,
                        "rrf_rank": 1,
                    }
                ]
            }
        return {
            "docs": [
                {
                    "filename": "ies_paper_cn.pdf",
                    "page_number": 3,
                    "text": "电负荷与冷负荷采用 8、16、24 多尺度 patch。",
                    "chunk_id": "ies::p3::l2::0",
                    "rerank_score": 0.99,
                    "rrf_rank": 1,
                }
            ]
        }

    def _slow_web(query: str, max_results: int = 4) -> dict:
        t_in = time.perf_counter()
        web_calls.append(query)
        time.sleep(0.18)
        t_out = time.perf_counter()
        if "web" not in r1_windows:
            r1_windows["web"] = (t_in, t_out)
        return {
            "ok": True,
            "results": [
                {
                    "title": "PatchTST & iTransformer Benchmark 2026",
                    "url": "https://example.org/patchtst-2026",
                    "snippet": "PatchTST uses fixed-length single-scale patching with channel independence.",
                }
            ],
        }

    llm = _DeepResearchStubLLM()
    orch = multi_agent_module.AuroraMultiAgentOrchestrator(
        llm=llm,
        router_llm=llm,
        verifier_llm=llm,
        checkpointer=SQLAlchemyCheckpointSaver(session_factory=isolated_db["SessionLocal"]),
        rag_runner=_slow_kb,
        web_search_runner=_slow_web,
    )

    res = orch.invoke(
        {
            "messages": [HumanMessage(content="深度研究对比本地论文与最新 SOTA")],
            "user_query": "深度研究对比本地论文与最新 SOTA",
            "user_id": "dr_user",
            "session_id": "dr_sess",
            "kb_id": "default",
            "thread_id": "dr_user:dr_sess",
            "deep_research": True,
            "require_approval": False,
        }
    )

    # Deterministic proof of true concurrent execution: Round-1 KB and Web execution windows MUST overlap!
    assert len(kb_calls) == 2
    assert len(web_calls) == 1
    kb_start, kb_end = r1_windows["kb"]
    web_start, web_end = r1_windows["web"]
    assert max(kb_start, web_start) < min(kb_end, web_end), (
        f"Expected overlapping parallel execution windows, got kb={r1_windows['kb']} web={r1_windows['web']}"
    )

    trace = res["rag_trace"]
    assert trace["deep_research"] is True
    assert trace["route"] == "deep_research"
    assert trace["research_rounds"] == 2
    assert trace["parallel_task_count"] == 3
    assert trace["kb_sources_count"] == 2
    assert trace["web_sources_count"] == 1
    assert len(trace["research_plan"]) == 3
    assert len(trace["reflection_notes"]) == 2

    # Unified sequential citation numbering [1, 2, 3] covering both kb and web
    cites = res["citations"]
    assert [c["id"] for c in cites] == [1, 2, 3]
    assert {c["source_type"] for c in cites} == {"kb", "web"}
    assert res["verification"]["supported"] is True

    # Turn 2 on SAME thread_id must reset research_findings (no stale findings leaking from Turn 1!)
    res2 = orch.invoke(
        {
            "messages": [HumanMessage(content="深度研究第二次查询")],
            "user_query": "深度研究第二次查询",
            "user_id": "dr_user",
            "session_id": "dr_sess",
            "kb_id": "default",
            "thread_id": "dr_user:dr_sess",
            "deep_research": True,
            "require_approval": False,
        }
    )
    # Reflector now sees reflect_calls >= 2 -> finishes in 1 round with exactly 2 parallel tasks (not 3 + 2 = 5!)
    assert res2["rag_trace"]["research_rounds"] == 1
    assert res2["rag_trace"]["parallel_task_count"] == 2


def test_deep_research_hitl_rejection_falls_back_to_local_kb_only(isolated_db):
    """When require_approval=True in Deep Research, rejecting web fan-out runs ONLY local KB tasks."""
    import asyncio

    kb_calls: list[str] = []
    web_calls: list[str] = []

    def _kb(query: str, kb_id: str = "default") -> dict:
        kb_calls.append(query)
        return {
            "docs": [
                {
                    "filename": "ies_paper_cn.pdf",
                    "page_number": 1,
                    "text": "本地知识库核心摘要。",
                    "chunk_id": "ies::p1::l2::0",
                }
            ]
        }

    def _web(query: str, max_results: int = 4) -> dict:
        web_calls.append(query)
        return {"ok": True, "results": []}

    llm = _DeepResearchStubLLM()
    llm.reflect_calls = 5  # Finish in 1 round after resume
    orch = multi_agent_module.AuroraMultiAgentOrchestrator(
        llm=llm,
        router_llm=llm,
        verifier_llm=llm,
        checkpointer=SQLAlchemyCheckpointSaver(session_factory=isolated_db["SessionLocal"]),
        rag_runner=_kb,
        web_search_runner=_web,
    )

    thread_id = "hitl_dr:sess1"
    paused = orch.invoke(
        {
            "messages": [HumanMessage(content="深度研究本地与公网方案")],
            "user_query": "深度研究本地与公网方案",
            "user_id": "hitl_dr",
            "session_id": "sess1",
            "kb_id": "default",
            "thread_id": thread_id,
            "deep_research": True,
            "require_approval": True,
        }
    )
    assert paused.get("__interrupt__")
    assert web_calls == []
    assert kb_calls == []

    async def _resume_reject():
        chunks = []
        async for msg, _meta in orch.astream_resume(thread_id, {"approved": False, "note": "仅查本地"}):
            chunks.append(getattr(msg, "content", ""))
        return "".join(chunks), await orch.aget_thread_values(thread_id)

    text, values = asyncio.run(_resume_reject())
    assert text
    assert len(kb_calls) == 1
    assert web_calls == []  # External web search was never executed!
    assert values["rag_trace"]["hitl_triggered"] is True
    assert values["rag_trace"]["hitl_approved"] is False
    assert values["rag_trace"]["web_sources_count"] == 0


def test_healthz_readyz_and_sliding_window_rate_limit(isolated_db, monkeypatch):
    """Verify /healthz, /readyz (ok + 503 on DB error), and HTTP 429 + Retry-After rate limiting."""
    from api import deps as api_module
    import app as app_module
    from core import rate_limit as rl_module
    from db import database as database_module

    monkeypatch.setattr(app_module, "init_db", lambda: None)
    monkeypatch.setattr(api_module, "redis_cache", isolated_db["cache"])
    monkeypatch.setattr(api_module.milvus_manager, "_get_client", lambda: SimpleNamespace(has_collection=lambda _c: True))

    # Strict low limit (2 req/min) to verify 429 enforcement on /auth/login
    test_limiter = SlidingWindowRateLimiter(redis_cache=isolated_db["cache"], enabled=True)
    monkeypatch.setattr(api_module, "rate_limiter", test_limiter)
    monkeypatch.setattr(rl_module, "RATE_LIMIT_AUTH_PER_MIN", 2)

    test_app = app_module.create_app()
    with TestClient(test_app) as client:
        # 1. /healthz
        hz = client.get("/healthz")
        assert hz.status_code == 200
        assert hz.json()["status"] == "ok"

        # 2. /readyz (healthy)
        rz = client.get("/readyz")
        assert rz.status_code == 200
        body = rz.json()
        assert body["status"] == "ready"
        assert body["checks"]["postgres"]["status"] == "ok"
        assert body["checks"]["redis"]["status"] == "ok"
        assert body["checks"]["milvus"]["status"] == "ok"

        # 3. Sliding-window rate limit triggers 429 on 3rd attempt with Retry-After header
        r1 = client.post("/auth/login", json={"username": "nobody", "password": "bad"})
        r2 = client.post("/auth/login", json={"username": "nobody", "password": "bad"})
        r3 = client.post("/auth/login", json={"username": "nobody", "password": "bad"})
        assert r1.status_code == 401
        assert r2.status_code == 401
        assert r3.status_code == 429
        assert int(r3.headers.get("retry-after", "0")) >= 1

        # 4. /readyz returns 503 when PostgreSQL is unreachable
        class _BrokenEngine:
            def connect(self):
                raise RuntimeError("pg down")

        monkeypatch.setattr(database_module, "engine", _BrokenEngine())
        rz_down = client.get("/readyz")
        assert rz_down.status_code == 503
        assert rz_down.json()["status"] == "not_ready"


def test_semantic_cache_redis_hash_stats_shared_across_workers(isolated_db):
    """Two independent SemanticCacheService instances (multi-worker simulation) share unified Redis Hash stats."""
    shared_cache = isolated_db["cache"]

    class _UnitEmbed:
        def get_embeddings(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    worker_a = SemanticCacheService(redis_cache=shared_cache, embedding_service=_UnitEmbed(), enabled=True)
    worker_b = SemanticCacheService(redis_cache=shared_cache, embedding_service=_UnitEmbed(), enabled=True)

    trace = {"route": "knowledge_base", "verification": {"supported": True, "groundedness_score": 1.0}}
    assert worker_a.store("多进程语义缓存统计测试问题", "已命中回答", trace, kb_id="default", original_latency_ms=1500.0, original_tokens=500)
    hit = worker_b.lookup("多进程语义缓存统计测试问题", kb_id="default")
    assert hit is not None
    assert hit["match_type"] == "exact"

    # Worker A sees Worker B's lookup/hit/saved_tokens via shared Redis Hash!
    stats_a = worker_a.get_stats()
    stats_b = worker_b.get_stats()
    assert stats_a["stats_source"] == "redis"
    assert stats_a["stores"] == 1
    assert stats_a["hits"] == 1
    assert stats_a["saved_tokens"] == 500
    assert stats_a == stats_b


def test_ingestion_recovers_stale_zombie_jobs_on_startup(isolated_db):
    """Startup recovery marks interrupted queued/parsing IngestionJobs as failed while leaving completed jobs intact."""
    db = isolated_db["SessionLocal"]()
    db.add_all(
        [
            IngestionJob(
                job_id="zombie_1",
                kb_id="default",
                filename="stuck.pdf",
                file_hash="1" * 64,
                file_size=100,
                status="parsing",
                progress=30,
                stage_message="解析中",
                created_by="admin",
            ),
            IngestionJob(
                job_id="done_1",
                kb_id="default",
                filename="ok.pdf",
                file_hash="2" * 64,
                file_size=100,
                status="completed",
                progress=100,
                stage_message="完成",
                created_by="admin",
            ),
        ]
    )
    db.commit()
    db.close()

    svc = ingestion_module.DocumentIngestionService(max_workers=1)
    try:
        recovered = svc.recover_stale_jobs()
        assert recovered == 1
        z = svc.get_job("zombie_1")
        d = svc.get_job("done_1")
        assert z is not None and z["status"] == "failed" and z["error_message"] == "interrupted_by_server_restart"
        assert d is not None and d["status"] == "completed"
    finally:
        svc.shutdown(wait=False)
