"""LangGraph Agentic RAG workflow: retrieve -> grade -> adaptive rewrite -> expanded retrieve."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from agents.tools import emit_rag_step
from rag.retriever import (
    _sort_key_for_doc,
    generate_hypothetical_document,
    retrieve_documents,
    step_back_expand,
)

load_dotenv()

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")
GRADE_MODEL = os.getenv("GRADE_MODEL") or MODEL

_grader_model = None
_router_model = None


def _get_grader_model():
    global _grader_model
    if not API_KEY or not GRADE_MODEL:
        return None
    if _grader_model is None:
        _grader_model = init_chat_model(
            model=GRADE_MODEL,
            model_provider="openai",
            api_key=API_KEY,
            base_url=BASE_URL,
            temperature=0,
            stream_usage=True,
        )
    return _grader_model


def _get_router_model():
    global _router_model
    if not API_KEY or not MODEL:
        return None
    if _router_model is None:
        _router_model = init_chat_model(
            model=MODEL,
            model_provider="openai",
            api_key=API_KEY,
            base_url=BASE_URL,
            temperature=0,
            stream_usage=True,
        )
    return _router_model


GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
)


class GradeDocuments(BaseModel):
    """Grade documents using a binary score for relevance check."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )


class RewriteStrategy(BaseModel):
    """Choose a query expansion strategy."""

    strategy: Literal["step_back", "hyde", "complex"]


class RAGState(TypedDict):
    question: str
    query: str
    context: str
    docs: List[dict]
    route: Optional[str]
    expansion_type: Optional[str]
    expanded_query: Optional[str]
    step_back_question: Optional[str]
    step_back_answer: Optional[str]
    hypothetical_doc: Optional[str]
    rag_trace: Optional[dict]
    retrieval_overrides: Optional[Dict[str, Any]]


def _format_docs(docs: List[dict]) -> str:
    if not docs:
        return ""
    chunks = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("filename", "Unknown")
        page = doc.get("page_number", "N/A")
        prefix = (doc.get("context_prefix") or "").strip()
        text = doc.get("text", "")
        body = f"{prefix}\n{text}" if prefix and not text.startswith(prefix) else text
        chunks.append(f"[{i}] {source} (Page {page}):\n{body}")
    return "\n\n---\n\n".join(chunks)


def retrieve_initial(state: RAGState) -> RAGState:
    query = state["question"]
    overrides = dict(state.get("retrieval_overrides") or {})
    top_k = int(overrides.pop("top_k", 5))

    emit_rag_step("🔍", "正在检索知识库...", f"查询: {query[:50]}")
    retrieved = retrieve_documents(query, top_k=top_k, **overrides)
    results = retrieved.get("docs", [])
    retrieve_meta = retrieved.get("meta", {})
    context = _format_docs(results)

    emit_rag_step(
        "🧱",
        "三级分块混合检索",
        (
            f"叶子层 L{retrieve_meta.get('leaf_retrieve_level', 3)} 召回，"
            f"候选 {retrieve_meta.get('candidate_k', 0)}，"
            f"原生BM25: {bool(retrieve_meta.get('native_bm25'))}"
        ),
    )
    emit_rag_step(
        "🧩",
        "Auto-merging + 精排",
        (
            f"合并替换: {retrieve_meta.get('auto_merge_replaced_chunks', 0)}，"
            f"Rerank({retrieve_meta.get('rerank_provider', 'none')}): {bool(retrieve_meta.get('rerank_applied'))}"
        ),
    )
    emit_rag_step(
        "✅",
        f"检索完成，找到 {len(results)} 个片段",
        f"模式: {retrieve_meta.get('retrieval_mode', 'hybrid')} ({retrieve_meta.get('retrieval_latency_ms', 0)}ms)",
    )
    rag_trace = {
        "tool_used": True,
        "tool_name": "search_knowledge_base",
        "query": query,
        "expanded_query": query,
        "retrieved_chunks": results,
        "initial_retrieved_chunks": results,
        "retrieval_stage": "initial",
        "rerank_enabled": retrieve_meta.get("rerank_enabled"),
        "rerank_applied": retrieve_meta.get("rerank_applied"),
        "rerank_provider": retrieve_meta.get("rerank_provider"),
        "rerank_model": retrieve_meta.get("rerank_model"),
        "rerank_endpoint": retrieve_meta.get("rerank_endpoint"),
        "rerank_error": retrieve_meta.get("rerank_error"),
        "rerank_latency_ms": retrieve_meta.get("rerank_latency_ms"),
        "retrieval_mode": retrieve_meta.get("retrieval_mode"),
        "native_bm25": retrieve_meta.get("native_bm25"),
        "contextual_chunks_count": retrieve_meta.get("contextual_chunks_count"),
        "retrieval_latency_ms": retrieve_meta.get("retrieval_latency_ms"),
        "candidate_k": retrieve_meta.get("candidate_k"),
        "leaf_retrieve_level": retrieve_meta.get("leaf_retrieve_level"),
        "auto_merge_enabled": retrieve_meta.get("auto_merge_enabled"),
        "auto_merge_applied": retrieve_meta.get("auto_merge_applied"),
        "auto_merge_threshold": retrieve_meta.get("auto_merge_threshold"),
        "auto_merge_replaced_chunks": retrieve_meta.get("auto_merge_replaced_chunks"),
        "auto_merge_steps": retrieve_meta.get("auto_merge_steps"),
    }
    return {
        "query": query,
        "docs": results,
        "context": context,
        "rag_trace": rag_trace,
    }


def grade_documents_node(state: RAGState) -> RAGState:
    grader = _get_grader_model()
    emit_rag_step("📊", "正在评估文档相关性...")
    if not grader:
        grade_update = {
            "grade_score": "unknown",
            "grade_route": "rewrite_question",
            "rewrite_needed": True,
        }
        rag_trace = dict(state.get("rag_trace", {}) or {})
        rag_trace.update(grade_update)
        return {"route": "rewrite_question", "rag_trace": rag_trace}

    question = state["question"]
    context = state.get("context", "")
    prompt = GRADE_PROMPT.format(question=question, context=context)
    try:
        response = grader.with_structured_output(GradeDocuments).invoke(
            [{"role": "user", "content": prompt}]
        )
        score = (response.binary_score or "").strip().lower()
    except Exception as exc:
        emit_rag_step("⚠️", "相关性评分失败，降级为查询重写", str(exc)[:120])
        grade_update = {
            "grade_score": "error",
            "grade_route": "rewrite_question",
            "rewrite_needed": True,
            "grade_error": str(exc),
        }
        rag_trace = dict(state.get("rag_trace", {}) or {})
        rag_trace.update(grade_update)
        return {"route": "rewrite_question", "rag_trace": rag_trace}

    route = "generate_answer" if score == "yes" else "rewrite_question"
    if route == "generate_answer":
        emit_rag_step("✅", "文档相关性评估通过", f"评分: {score}")
    else:
        emit_rag_step("⚠️", "文档相关性不足，将重写查询", f"评分: {score}")

    grade_update = {
        "grade_score": score,
        "grade_route": route,
        "rewrite_needed": route == "rewrite_question",
    }
    rag_trace = dict(state.get("rag_trace", {}) or {})
    rag_trace.update(grade_update)
    return {"route": route, "rag_trace": rag_trace}


def rewrite_question_node(state: RAGState) -> RAGState:
    question = state["question"]
    emit_rag_step("✏️", "正在重写查询...")
    router = _get_router_model()
    strategy = "step_back"
    if router:
        prompt = (
            "请根据用户问题选择最合适的查询扩展策略，仅输出策略名。\n"
            "- step_back：包含具体名称、日期、代码等细节，需要先理解通用概念的问题。\n"
            "- hyde：模糊、概念性、需要解释或定义的问题。\n"
            "- complex：多步骤、需要分解或综合多种信息的复杂问题。\n"
            f"用户问题：{question}"
        )
        try:
            decision = router.with_structured_output(RewriteStrategy).invoke(
                [{"role": "user", "content": prompt}]
            )
            strategy = decision.strategy
        except Exception:
            strategy = "step_back"

    expanded_query = question
    step_back_question = ""
    step_back_answer = ""
    hypothetical_doc = ""

    if strategy in ("step_back", "complex"):
        emit_rag_step("🧠", f"使用策略: {strategy}", "生成退步问题")
        step_back = step_back_expand(question)
        step_back_question = step_back.get("step_back_question", "")
        step_back_answer = step_back.get("step_back_answer", "")
        expanded_query = step_back.get("expanded_query", question)

    if strategy in ("hyde", "complex"):
        emit_rag_step("📝", "HyDE 假设性文档生成中...")
        hypothetical_doc = generate_hypothetical_document(question)

    rag_trace = dict(state.get("rag_trace", {}) or {})
    rag_trace.update(
        {
            "rewrite_strategy": strategy,
            "rewrite_query": expanded_query,
        }
    )

    return {
        "expansion_type": strategy,
        "expanded_query": expanded_query,
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "hypothetical_doc": hypothetical_doc,
        "rag_trace": rag_trace,
    }


def retrieve_expanded(state: RAGState) -> RAGState:
    strategy = state.get("expansion_type") or "step_back"
    original_question = state["question"]
    overrides = dict(state.get("retrieval_overrides") or {})
    top_k = int(overrides.pop("top_k", 5))

    emit_rag_step("🔄", "使用扩展查询重新检索...", f"策略: {strategy}")
    results: List[dict] = []
    rerank_applied_any = False
    rerank_enabled_any = False
    rerank_provider = None
    rerank_model = None
    rerank_endpoint = None
    rerank_errors = []
    retrieval_mode = None
    native_bm25 = None
    candidate_k = None
    leaf_retrieve_level = None
    auto_merge_enabled = None
    auto_merge_applied = False
    auto_merge_threshold = None
    auto_merge_replaced_chunks = 0
    auto_merge_steps = 0

    def _collect_meta(meta: dict, label: str) -> None:
        nonlocal rerank_applied_any, rerank_enabled_any, rerank_provider, rerank_model, rerank_endpoint
        nonlocal retrieval_mode, native_bm25, candidate_k, leaf_retrieve_level
        nonlocal auto_merge_enabled, auto_merge_applied, auto_merge_threshold
        nonlocal auto_merge_replaced_chunks, auto_merge_steps

        rerank_applied_any = rerank_applied_any or bool(meta.get("rerank_applied"))
        rerank_enabled_any = rerank_enabled_any or bool(meta.get("rerank_enabled"))
        rerank_provider = rerank_provider or meta.get("rerank_provider")
        rerank_model = rerank_model or meta.get("rerank_model")
        rerank_endpoint = rerank_endpoint or meta.get("rerank_endpoint")
        if meta.get("rerank_error"):
            rerank_errors.append(f"{label}:{meta.get('rerank_error')}")
        retrieval_mode = retrieval_mode or meta.get("retrieval_mode")
        if native_bm25 is None:
            native_bm25 = meta.get("native_bm25")
        candidate_k = candidate_k or meta.get("candidate_k")
        leaf_retrieve_level = leaf_retrieve_level or meta.get("leaf_retrieve_level")
        auto_merge_enabled = (
            auto_merge_enabled if auto_merge_enabled is not None else meta.get("auto_merge_enabled")
        )
        auto_merge_applied = auto_merge_applied or bool(meta.get("auto_merge_applied"))
        auto_merge_threshold = auto_merge_threshold or meta.get("auto_merge_threshold")
        auto_merge_replaced_chunks += int(meta.get("auto_merge_replaced_chunks") or 0)
        auto_merge_steps += int(meta.get("auto_merge_steps") or 0)

    if strategy in ("hyde", "complex"):
        hypothetical_doc = state.get("hypothetical_doc") or generate_hypothetical_document(original_question)
        # Critical fix: retrieve using HyDE passage, but Cross-Encoder Rerank strictly against original_question!
        retrieved_hyde = retrieve_documents(
            hypothetical_doc,
            top_k=top_k,
            rerank_query=original_question,
            **overrides,
        )
        results.extend(retrieved_hyde.get("docs", []))
        hyde_meta = retrieved_hyde.get("meta", {})
        emit_rag_step(
            "🧱",
            "HyDE 三级检索（原问题精排）",
            (
                f"L{hyde_meta.get('leaf_retrieve_level', 3)} 召回，"
                f"候选 {hyde_meta.get('candidate_k', 0)}，"
                f"合并替换 {hyde_meta.get('auto_merge_replaced_chunks', 0)}"
            ),
        )
        _collect_meta(hyde_meta, "hyde")

    if strategy in ("step_back", "complex"):
        expanded_query = state.get("expanded_query") or original_question
        retrieved_stepback = retrieve_documents(
            expanded_query,
            top_k=top_k,
            rerank_query=original_question,
            **overrides,
        )
        results.extend(retrieved_stepback.get("docs", []))
        step_meta = retrieved_stepback.get("meta", {})
        emit_rag_step(
            "🧱",
            "Step-back 三级检索（原问题精排）",
            (
                f"L{step_meta.get('leaf_retrieve_level', 3)} 召回，"
                f"候选 {step_meta.get('candidate_k', 0)}，"
                f"合并替换 {step_meta.get('auto_merge_replaced_chunks', 0)}"
            ),
        )
        _collect_meta(step_meta, "step_back")

    # Deduplicate by chunk_id (keeping the highest-scored occurrence) and sort cleanly.
    best_by_key: Dict[Any, dict] = {}
    for item in results:
        key = item.get("chunk_id") or (item.get("filename"), item.get("page_number"), item.get("text"))
        prev = best_by_key.get(key)
        if prev is None or _sort_key_for_doc(item) > _sort_key_for_doc(prev):
            best_by_key[key] = dict(item)

    deduped = sorted(best_by_key.values(), key=_sort_key_for_doc, reverse=True)[: max(top_k, 6)]
    for idx, item in enumerate(deduped, 1):
        item["rrf_rank"] = idx

    context = _format_docs(deduped)
    emit_rag_step("✅", f"扩展检索完成，共 {len(deduped)} 个片段")
    rag_trace = dict(state.get("rag_trace", {}) or {})
    rag_trace.update(
        {
            "expanded_query": state.get("expanded_query") or original_question,
            "step_back_question": state.get("step_back_question", ""),
            "step_back_answer": state.get("step_back_answer", ""),
            "hypothetical_doc": state.get("hypothetical_doc", ""),
            "expansion_type": strategy,
            "retrieved_chunks": deduped,
            "expanded_retrieved_chunks": deduped,
            "retrieval_stage": "expanded",
            "rerank_enabled": rerank_enabled_any,
            "rerank_applied": rerank_applied_any,
            "rerank_provider": rerank_provider,
            "rerank_model": rerank_model,
            "rerank_endpoint": rerank_endpoint,
            "rerank_error": "; ".join(rerank_errors) if rerank_errors else None,
            "retrieval_mode": retrieval_mode,
            "native_bm25": native_bm25,
            "candidate_k": candidate_k,
            "leaf_retrieve_level": leaf_retrieve_level,
            "auto_merge_enabled": auto_merge_enabled,
            "auto_merge_applied": auto_merge_applied,
            "auto_merge_threshold": auto_merge_threshold,
            "auto_merge_replaced_chunks": auto_merge_replaced_chunks,
            "auto_merge_steps": auto_merge_steps,
        }
    )
    return {"docs": deduped, "context": context, "rag_trace": rag_trace}


def build_rag_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_question", rewrite_question_node)
    graph.add_node("retrieve_expanded", retrieve_expanded)

    graph.set_entry_point("retrieve_initial")
    graph.add_edge("retrieve_initial", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        lambda state: state.get("route"),
        {
            "generate_answer": END,
            "rewrite_question": "rewrite_question",
        },
    )
    graph.add_edge("rewrite_question", "retrieve_expanded")
    graph.add_edge("retrieve_expanded", END)
    return graph.compile()


rag_graph = build_rag_graph()


def run_rag_graph(question: str, *, retrieval_overrides: Optional[Dict[str, Any]] = None) -> dict:
    return rag_graph.invoke(
        {
            "question": question,
            "query": question,
            "context": "",
            "docs": [],
            "route": None,
            "expansion_type": None,
            "expanded_query": None,
            "step_back_question": None,
            "step_back_answer": None,
            "hypothetical_doc": None,
            "rag_trace": None,
            "retrieval_overrides": retrieval_overrides,
        }
    )
