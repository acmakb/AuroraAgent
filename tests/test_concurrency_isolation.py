"""P0 concurrency isolation tests: verify ContextVar TurnExecutionContext eliminates cross-talk."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Iterator, List

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from agents import runtime as agent_module
from agents import tools as tools_module


class ScriptedToolChatModel(BaseChatModel):
    """Deterministic fake chat model that issues tool calls then streams a tagged final answer."""

    responses: List[AIMessage]
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted_mock"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self.responses[self.cursor]
        self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop=None,
        run_manager=None,
        **kwargs,
    ) -> Iterator[ChatGenerationChunk]:
        msg = self.responses[self.cursor]
        self.cursor += 1
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls)
        )


def test_concurrent_streams_have_zero_cross_talk(isolated_db, monkeypatch):
    """8 simultaneous streaming turns with staggered thread-pool tools must never cross-leak steps or traces."""
    from db.models import User

    db = isolated_db["SessionLocal"]()
    for idx in range(8):
        db.add(User(username=f"user_{idx}", password_hash="x", role="user"))
    db.commit()
    db.close()

    monkeypatch.setattr(agent_module, "storage", isolated_db["storage"])

    # Mock Tavily HTTP call with per-query delay so worker threads overlap heavily.
    class _FakeResponse:
        status_code = 200

        def __init__(self, query: str):
            self._query = query

        def json(self):
            return {
                "answer": f"answer_for_{self._query}",
                "results": [
                    {
                        "title": f"Title-{self._query}",
                        "url": f"https://example.com/{self._query}",
                        "content": f"Snippet for {self._query}",
                        "score": 0.99,
                    }
                ],
            }

    def _fake_tavily_post(url, headers=None, json=None, timeout=None):
        q = json["query"]
        # Deliberately stagger durations so earlier/later requests interleave across worker threads.
        idx = int(q.split("_")[-1])
        time.sleep(0.015 * ((8 - idx) % 5 + 1))
        tools_module.emit_rag_step("🔎", f"worker-step-{q}", f"tid={threading.get_ident()}")
        return _FakeResponse(q)

    monkeypatch.setattr(tools_module, "TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setattr(tools_module.requests, "post", _fake_tavily_post)

    # Dispatch a fresh mock agent per request so each user calls search_web with their own tag.
    class _PerRequestAgentProxy:
        async def astream(self, payload, stream_mode="messages", config=None):
            user_text = payload["messages"][-1].content
            llm = ScriptedToolChatModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "search_web",
                                "args": {"query": user_text, "topic": "general"},
                                "id": f"call_{user_text}",
                            }
                        ],
                    ),
                    AIMessage(content=f"FINAL_REPLY::{user_text}"),
                ]
            )
            ag = create_agent(model=llm, tools=[tools_module.search_web])
            async for chunk in ag.astream(payload, stream_mode=stream_mode, config=config):
                yield chunk

    monkeypatch.setattr(agent_module, "agent", _PerRequestAgentProxy())

    async def _run_user(idx: int):
        tag = f"query_{idx}"
        events = []
        async for raw in agent_module.chat_with_agent_stream(
            user_text=tag,
            user_id=f"user_{idx}",
            session_id=f"sess_{idx}",
        ):
            line = raw.strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                events.append({"type": "done"})
            else:
                events.append(json.loads(body))
        return idx, tag, events

    async def _run_all():
        return await asyncio.gather(*(_run_user(i) for i in range(8)))

    results = asyncio.run(_run_all())

    for idx, tag, events in results:
        step_events = [e["step"] for e in events if e.get("type") == "rag_step"]
        content_text = "".join(e["content"] for e in events if e.get("type") == "content")
        trace_events = [e["rag_trace"] for e in events if e.get("type") == "trace"]

        assert content_text == f"FINAL_REPLY::{tag}"
        assert len(trace_events) == 1
        trace = trace_events[0]

        # Every live SSE step belongs strictly to this user's query tag.
        assert len(step_events) == 2
        assert step_events[0]["detail"] == tag
        assert step_events[1]["label"] == f"worker-step-{tag}"
        for step in step_events:
            for other_idx in range(8):
                if other_idx != idx:
                    assert f"query_{other_idx}" not in step["label"]
                    assert f"query_{other_idx}" not in step["detail"]

        # Trace emitted in SSE and saved in DB belongs strictly to this user.
        assert trace["web_search_query"] == tag
        assert trace["tool_sequence"] == ["search_web"]
        assert len(trace["tool_calls"]) == 1
        assert trace["tool_calls"][0]["input_summary"] == tag

        saved = isolated_db["storage"].get_session_messages(f"user_{idx}", f"sess_{idx}")
        assert len(saved) == 2
        assert saved[1]["content"] == f"FINAL_REPLY::{tag}"
        assert saved[1]["rag_trace"]["web_search_query"] == tag


def test_tool_call_guard_isolated_between_concurrent_turns(monkeypatch):
    """Hitting a per-turn tool call limit in turn A must never block turn B."""

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"results": [{"title": "OK", "url": "https://example.com", "content": "ok"}]}

    monkeypatch.setattr(tools_module, "TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(tools_module.requests, "post", lambda *a, **kw: _FakeResp())

    results = {}

    def _run_turn(name: str):
        with tools_module.turn_execution_context() as ctx:
            first = tools_module.search_web.invoke({"query": f"first_{name}"})
            time.sleep(0.03)
            second = tools_module.search_web.invoke({"query": f"second_{name}"})
            results[name] = (first, second, ctx.get_rag_trace())

    threads = [threading.Thread(target=_run_turn, args=(f"T{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for i in range(4):
        first, second, trace = results[f"T{i}"]
        assert "Web Search Query:" in first
        assert "TOOL_CALL_LIMIT_REACHED" in second
        assert trace["web_search_query"] == f"first_T{i}"
        assert len(trace["tool_calls"]) == 1


def test_stream_early_abort_cancels_worker_without_contextvar_error(isolated_db, monkeypatch):
    """Closing the SSE async generator early (AbortController) must cancel cleanly with no ContextVar reset crash."""
    from db.models import User

    db = isolated_db["SessionLocal"]()
    db.add(User(username="abort_user", password_hash="x", role="user"))
    db.commit()
    db.close()
    monkeypatch.setattr(agent_module, "storage", isolated_db["storage"])

    cancelled = asyncio.Event()

    class _SlowAgent:
        async def astream(self, payload, stream_mode="messages", config=None):
            try:
                yield AIMessageChunk(content="first-chunk"), {}
                await asyncio.sleep(5.0)
                yield AIMessageChunk(content="never-sent"), {}
            except asyncio.CancelledError:
                cancelled.set()
                raise

    monkeypatch.setattr(agent_module, "agent", _SlowAgent())

    async def _run_and_abort():
        gen = agent_module.chat_with_agent_stream("hello", "abort_user", "abort_sess")
        first = await gen.__anext__()
        assert "first-chunk" in first
        # Simulate Starlette closing the generator from a different Task/Context
        close_task = asyncio.create_task(gen.aclose())
        await close_task
        await asyncio.wait_for(cancelled.wait(), timeout=2.0)

    asyncio.run(_run_and_abort())


def test_multi_tool_trace_merge_preserves_prior_calls_and_steps():
    """Calling multiple tools in one turn must accumulate tool_sequence, tool_calls, and tool_steps."""
    with tools_module.turn_execution_context() as ctx:
        ctx.emit_step("🌐", "Searching the web", "ai news")
        ctx.record_tool_call("search_web", input_summary="ai news", output_summary="5 result(s)")
        ctx.emit_step("🔍", "正在检索知识库...", "查询: architecture")
        ctx.merge_rag_context(
            {
                "rag_trace": {
                    "tool_used": True,
                    "tool_name": "search_knowledge_base",
                    "retrieval_mode": "hybrid",
                    "retrieved_chunks": [{"filename": "doc.pdf", "text": "hello"}],
                }
            }
        )
        ctx.record_tool_call("search_knowledge_base", input_summary="architecture", output_summary="1 chunk")

        trace = ctx.get_rag_trace()
        assert trace["tool_sequence"] == ["search_web", "search_knowledge_base"]
        assert trace["tool_name"] == "multiple_tools"
        assert len(trace["tool_calls"]) == 2
        assert len(trace["tool_steps"]) == 2
        assert trace["retrieval_mode"] == "hybrid"
