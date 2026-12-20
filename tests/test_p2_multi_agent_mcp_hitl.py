"""P2 tests: MCP 2.4 stdio server/client, LangGraph Multi-Agent, durable SQLAlchemy Checkpoint, HITL resume, Self-RAG citations."""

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
from mcp_integration.gateway import MCPClientGateway


class StreamingStubChatModel(BaseChatModel):
    """Deterministic fake chat model supporting astream + with_structured_output for Multi-Agent tests."""

    reply_text: str = "ST-Decoupled IES-Former 采用混合多尺度 patch [1]，在 24h 任务中表现优异 [2]。"
    structured_verdict: dict = {}

    @property
    def _llm_type(self) -> str:
        return "streaming_stub"

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply_text))])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop=None,
        run_manager=None,
        **kwargs,
    ) -> Iterator[ChatGenerationChunk]:
        mid = max(1, len(self.reply_text) // 2)
        for part in (self.reply_text[:mid], self.reply_text[mid:]):
            if part:
                yield ChatGenerationChunk(message=AIMessageChunk(content=part))

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop=None,
        run_manager=None,
        **kwargs,
    ) -> AsyncIterator[ChatGenerationChunk]:
        for chunk in self._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
            yield chunk

    def with_structured_output(self, schema, **kwargs):
        verdict = self.structured_verdict

        class _StructuredRunnable:
            def invoke(self, _messages):
                if schema.__name__ == "GroundednessAudit":
                    return schema(
                        supported=verdict.get("supported", True),
                        groundedness_score=verdict.get("groundedness_score", 0.96),
                        unsupported_claims=verdict.get("unsupported_claims", []),
                        verdict=verdict.get("verdict", "所有关键陈述均被编号来源 [1][2] 完整支撑。"),
                    )
                return schema(
                    route=verdict.get("route", "direct_chat"),
                    web_mode=verdict.get("web_mode", "search"),
                    weather_location=verdict.get("weather_location", ""),
                    reason=verdict.get("reason", "mock route"),
                )

        return _StructuredRunnable()


def test_mcp_2_4_stdio_discovery_and_ssrf_tool_call():
    """Real MCP 2.4 stdio ClientSession must discover all 5 tools + resource and enforce SSRF guard."""
    gateway = MCPClientGateway()

    async def _run():
        servers = await gateway.alist_servers(force_refresh=True)
        assert len(servers) >= 1
        aurora = next(s for s in servers if s["name"] == "aurora-tools")
        assert aurora["status"] == "connected"
        tool_names = {t["name"] for t in aurora["tools"]}
        assert {"web_search", "latest_news", "read_webpage", "get_weather", "kb_search"}.issubset(tool_names)
        resource_uris = {r["uri"] for r in aurora["resources"]}
        assert "aurora://kb/stats" in resource_uris

        blocked = await gateway.acall_tool("read_webpage", {"url": "http://169.254.169.254/latest/meta-data/"})
        assert blocked["ok"] is False
        assert "Rejected unsafe URL" in blocked["error"]
        assert blocked["mcp_server"] == "aurora-tools"

    asyncio.run(_run())


def test_deterministic_citation_audit_ignores_code_and_catches_invalid_indices():
    """Citation audit must ignore [1] inside code blocks and detect out-of-range hallucinated indices."""
    citations = [{"id": 1, "title": "doc1"}, {"id": 2, "title": "doc2"}]
    answer = (
        "核心结论见 [1]，此外代码 `arr[9]` 和\n```python\nx = items[8]\n```\n"
        "不应被误判；但正文里的 [2] 有效，而 [5] 属于越界幻觉引用。"
    )
    audit = multi_agent_module.audit_citations_deterministic(answer, citations)
    assert audit["cited_indices"] == [1, 2]
    assert audit["invalid_citations"] == [5]
    assert audit["citation_count"] == 2
    assert audit["total_sources"] == 2


def test_multi_agent_kb_subgraph_produces_verified_citations(isolated_db, monkeypatch):
    """Knowledge-base query routes to RAG 2.0 expert, synthesizes inline [1][2] citations, and runs Self-RAG verifier."""
    db = isolated_db["SessionLocal"]()
    db.add(User(username="kb_user", password_hash="x", role="user"))
    db.commit()
    db.close()

    def _fake_rag(query: str) -> dict:
        return {
            "docs": [
                {
                    "filename": "ies_paper_cn.pdf",
                    "page_number": 1,
                    "text": "电负荷和冷负荷使用多尺度 patch [8, 16, 24 小时]，热负荷使用单一尺度 [16 小时]。",
                    "context_prefix": "[上下文] 混合多尺度 Patch 策略说明",
                    "rerank_score": 0.94,
                    "rrf_rank": 1,
                    "chunk_id": "ies_paper_cn.pdf::p1::l2::0",
                },
                {
                    "filename": "ies_paper_cn.pdf",
                    "page_number": 4,
                    "text": "24h 预测中电负荷 MAE 为 857.76，相比 DLinear 降低 10.0%。",
                    "context_prefix": "[上下文] 24 小时预测精度分析",
                    "rerank_score": 0.89,
                    "rrf_rank": 2,
                    "chunk_id": "ies_paper_cn.pdf::p4::l2::1",
                },
            ],
            "rag_trace": {
                "tool_used": True,
                "tool_name": "search_knowledge_base",
                "retrieval_mode": "hybrid_native_bm25",
                "native_bm25": True,
                "rerank_applied": True,
                "rerank_provider": "local",
            },
        }

    stub_llm = StreamingStubChatModel(
        reply_text="电冷负荷采用 [8, 16, 24] 多尺度 patch [1]，24h 电负荷 MAE 为 857.76 [2]。"
    )
    orch = multi_agent_module.AuroraMultiAgentOrchestrator(
        llm=stub_llm,
        router_llm=stub_llm,
        verifier_llm=stub_llm,
        checkpointer=SQLAlchemyCheckpointSaver(session_factory=isolated_db["SessionLocal"]),
        rag_runner=_fake_rag,
    )
    monkeypatch.setattr(agent_module, "agent", orch)
    monkeypatch.setattr(agent_module, "storage", isolated_db["storage"])

    async def _run():
        events = []
        async for raw in agent_module.chat_with_agent_stream(
            "这篇论文里 ST-Decoupled IES-Former 的多尺度 patch 和 24h 结果是什么？",
            user_id="kb_user",
            session_id="kb_sess",
        ):
            line = raw.strip()
            if line.startswith("data: ") and line[6:] != "[DONE]":
                events.append(json.loads(line[6:]))
        return events

    events = asyncio.run(_run())
    content = "".join(e["content"] for e in events if e.get("type") == "content")
    traces = [e["rag_trace"] for e in events if e.get("type") == "trace"]
    steps = [e["step"]["label"] for e in events if e.get("type") == "rag_step"]

    assert "[1]" in content and "[2]" in content
    assert any("路由决策" in s for s in steps)
    assert any("Self-RAG 引用核验完成" in s for s in steps)
    assert len(traces) == 1
    trace = traces[0]
    assert trace["agent_architecture"] == "langgraph_multi_agent"
    assert trace["route"] == "knowledge_base"
    assert len(trace["citations"]) == 2
    assert trace["verification"]["supported"] is True
    assert trace["verification"]["cited_indices"] == [1, 2]
    assert trace["verification"]["groundedness_score"] == 0.96

    # Confirm persisted DB record keeps citations & verification
    saved = isolated_db["storage"].get_session_messages("kb_user", "kb_sess")
    assert len(saved) == 2
    assert saved[1]["rag_trace"]["verification"]["supported"] is True
    assert len(saved[1]["rag_trace"]["citations"]) == 2


def test_hitl_durable_checkpoint_pause_and_resume_across_orchestrator_restart(isolated_db, monkeypatch):
    """HITL interrupt must persist state to SQLAlchemy checkpoint and resume cleanly on a NEW orchestrator instance."""
    db = isolated_db["SessionLocal"]()
    db.add(User(username="hitl_user", password_hash="x", role="user"))
    db.commit()
    db.close()

    mcp_calls = []

    def _fake_mcp_call(tool_name, arguments, fallback_fn):
        mcp_calls.append((tool_name, arguments))
        return (
            {
                "ok": True,
                "title": "Example AI Architecture Report",
                "url": arguments["url"],
                "summary": "Summarizes modern MCP + LangGraph patterns.",
                "markdown": "# Report\nMCP decouples agent orchestration from tool execution.",
                "mcp_server": "aurora-tools",
                "mcp_tool": tool_name,
                "mcp_latency_ms": 120.0,
            },
            True,
        )

    monkeypatch.setattr(multi_agent_module, "_call_mcp_with_fallback", _fake_mcp_call)
    monkeypatch.setattr(multi_agent_module, "HITL_MODE", "auto")
    monkeypatch.setattr(agent_module, "storage", isolated_db["storage"])

    stub_llm = StreamingStubChatModel(
        reply_text="根据抓取的网页报告，MCP 实现了编排层与工具执行层的解耦 [1]。"
    )

    # Instance 1: triggers HITL interrupt on external URL scraping
    orch_1 = multi_agent_module.AuroraMultiAgentOrchestrator(
        llm=stub_llm,
        router_llm=stub_llm,
        verifier_llm=stub_llm,
        checkpointer=SQLAlchemyCheckpointSaver(session_factory=isolated_db["SessionLocal"]),
    )
    monkeypatch.setattr(agent_module, "agent", orch_1)

    async def _phase1_pause():
        events = []
        async for raw in agent_module.chat_with_agent_stream(
            "请帮我阅读并总结 https://example.com/ai-report",
            user_id="hitl_user",
            session_id="hitl_sess",
        ):
            line = raw.strip()
            if line.startswith("data: ") and line[6:] != "[DONE]":
                events.append(json.loads(line[6:]))
        return events

    events_1 = asyncio.run(_phase1_pause())
    interrupt_events = [e for e in events_1 if e.get("type") == "hitl_interrupt"]
    assert len(interrupt_events) == 1
    assert interrupt_events[0]["interrupt"]["action"] == "read_webpage"
    assert interrupt_events[0]["interrupt"]["target_url"] == "https://example.com/ai-report"
    # MCP tool must NOT have executed yet, and no premature empty message stored!
    assert mcp_calls == []
    assert isolated_db["storage"].get_session_messages("hitl_user", "hitl_sess") == []

    # Instance 2 (simulating full server restart!): resumes purely from durable SQLAlchemy checkpoint
    orch_2 = multi_agent_module.AuroraMultiAgentOrchestrator(
        llm=stub_llm,
        router_llm=stub_llm,
        verifier_llm=stub_llm,
        checkpointer=SQLAlchemyCheckpointSaver(session_factory=isolated_db["SessionLocal"]),
    )
    monkeypatch.setattr(agent_module, "agent", orch_2)

    async def _phase2_resume():
        events = []
        async for raw in agent_module.resume_agent_stream(
            "hitl_user",
            "hitl_sess",
            approved=True,
            note="批准抓取公开文档",
        ):
            line = raw.strip()
            if line.startswith("data: ") and line[6:] != "[DONE]":
                events.append(json.loads(line[6:]))
        return events

    events_2 = asyncio.run(_phase2_resume())
    content_2 = "".join(e["content"] for e in events_2 if e.get("type") == "content")
    traces_2 = [e["rag_trace"] for e in events_2 if e.get("type") == "trace"]

    assert len(mcp_calls) == 1
    assert mcp_calls[0][0] == "read_webpage"
    assert "解耦" in content_2
    assert len(traces_2) == 1
    assert traces_2[0]["mcp_used"] is True
    assert traces_2[0]["hitl_triggered"] is True
    assert traces_2[0]["hitl_approved"] is True
    assert traces_2[0]["citations"][0]["url"] == "https://example.com/ai-report"

    # Full turn is now persisted cleanly with original user prompt!
    saved = isolated_db["storage"].get_session_messages("hitl_user", "hitl_sess")
    assert len(saved) == 2
    assert "https://example.com/ai-report" in saved[0]["content"]
    assert "解耦" in saved[1]["content"]


def test_hitl_rejection_skips_external_mcp_call(isolated_db, monkeypatch):
    """Rejecting a HITL approval must resume cleanly without ever calling the external MCP tool."""
    db = isolated_db["SessionLocal"]()
    db.add(User(username="rej_user", password_hash="x", role="user"))
    db.commit()
    db.close()

    called = False

    def _should_not_call(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("External MCP tool must not execute when HITL is rejected")

    monkeypatch.setattr(multi_agent_module, "_call_mcp_with_fallback", _should_not_call)
    monkeypatch.setattr(multi_agent_module, "HITL_MODE", "auto")
    monkeypatch.setattr(agent_module, "storage", isolated_db["storage"])

    stub_llm = StreamingStubChatModel(reply_text="已尊重您的决定，未抓取外部网页。")
    orch = multi_agent_module.AuroraMultiAgentOrchestrator(
        llm=stub_llm,
        router_llm=stub_llm,
        verifier_llm=stub_llm,
        checkpointer=SQLAlchemyCheckpointSaver(session_factory=isolated_db["SessionLocal"]),
    )
    monkeypatch.setattr(agent_module, "agent", orch)

    async def _run():
        ev1 = [
            json.loads(raw.strip()[6:])
            async for raw in agent_module.chat_with_agent_stream(
                "联网搜一下最新技术动态",
                user_id="rej_user",
                session_id="rej_sess",
                require_approval=True,
            )
            if raw.strip().startswith("data: ") and raw.strip()[6:] != "[DONE]"
        ]
        assert any(e.get("type") == "hitl_interrupt" for e in ev1)

        ev2 = [
            json.loads(raw.strip()[6:])
            async for raw in agent_module.resume_agent_stream(
                "rej_user",
                "rej_sess",
                approved=False,
                note="不需要联网",
            )
            if raw.strip().startswith("data: ") and raw.strip()[6:] != "[DONE]"
        ]
        return ev2

    ev2 = asyncio.run(_run())
    assert not called
    traces = [e["rag_trace"] for e in ev2 if e.get("type") == "trace"]
    assert len(traces) == 1
    assert traces[0]["hitl_triggered"] is True
    assert traces[0]["hitl_approved"] is False


def test_api_mcp_servers_and_resume_user_isolation(isolated_db, monkeypatch):
    """GET /mcp/servers exposes discovered tools and POST /chat/resume enforces per-user thread isolation."""
    import app as app_module
    from core.auth import get_current_user
    from mcp_integration import gateway as mcp_gateway_module

    monkeypatch.setattr(app_module, "init_db", lambda: None)

    async def _fake_list_servers(force_refresh=False):
        return [
            {
                "name": "aurora-tools",
                "description": "mock",
                "transport": "stdio",
                "enabled": True,
                "status": "connected",
                "latency_ms": 12.5,
                "tool_count": 5,
                "tools": [{"name": "web_search", "description": "search", "input_schema": {}}],
                "resources": [{"uri": "aurora://kb/stats", "name": "stats"}],
                "error": None,
            }
        ]

    monkeypatch.setattr(mcp_gateway_module.mcp_gateway, "alist_servers", _fake_list_servers)
    orch = multi_agent_module.AuroraMultiAgentOrchestrator(
        llm=StreamingStubChatModel(),
        checkpointer=SQLAlchemyCheckpointSaver(session_factory=isolated_db["SessionLocal"]),
    )
    monkeypatch.setattr(agent_module, "agent", orch)

    test_app = app_module.create_app()
    test_app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        username="other_user", role="user"
    )

    with TestClient(test_app) as client:
        resp_mcp = client.get("/mcp/servers")
        assert resp_mcp.status_code == 200
        body = resp_mcp.json()
        assert body["enabled"] is True
        assert body["servers"][0]["name"] == "aurora-tools"
        assert body["servers"][0]["tool_count"] == 5

        # Calling /chat/resume for a session without pending interrupt for 'other_user' returns clean SSE error
        resp_resume = client.post(
            "/chat/resume",
            json={"session_id": "nonexistent_sess", "approved": True},
        )
        assert resp_resume.status_code == 200
        assert "没有待审批的中断任务" in resp_resume.text
