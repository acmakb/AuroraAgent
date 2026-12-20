"""Core RAG retrieval pipeline: Milvus 2.5 Hybrid/Dense/BM25 -> Auto-merging -> Multi-engine Rerank."""

from __future__ import annotations

from collections import defaultdict
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from rag.embedding import embedding_service as _embedding_service
from rag.milvus_client import MilvusManager
from rag.parent_chunk_store import ParentChunkStore
from rag.reranker import rerank_service as _rerank_service

load_dotenv()

ARK_API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")
AUTO_MERGE_ENABLED = os.getenv("AUTO_MERGE_ENABLED", "true").lower() != "false"
AUTO_MERGE_THRESHOLD = int(os.getenv("AUTO_MERGE_THRESHOLD", "2"))
LEAF_RETRIEVE_LEVEL = int(os.getenv("LEAF_RETRIEVE_LEVEL", "3"))

# 全局共享实例
_milvus_manager = MilvusManager()
_parent_chunk_store = ParentChunkStore()

_stepback_model = None


def _sort_key_for_doc(doc: dict) -> tuple[int, float, float]:
    """Rank strictly by rerank_score when present, otherwise by retrieval RRF/vector score."""
    rerank_score = doc.get("rerank_score")
    has_rerank = 1 if rerank_score is not None else 0
    return (
        has_rerank,
        float(rerank_score) if rerank_score is not None else 0.0,
        float(doc.get("score", 0.0) or 0.0),
    )


def _merge_to_parent_level(docs: List[dict], threshold: int = 2) -> Tuple[List[dict], int]:
    """Merge sibling chunks sharing the same parent_chunk_id while preserving best scores and ranks."""
    groups: Dict[str, List[dict]] = defaultdict(list)
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if parent_id:
            groups[parent_id].append(doc)

    merge_parent_ids = [parent_id for parent_id, children in groups.items() if len(children) >= threshold]
    if not merge_parent_ids:
        return docs, 0

    parent_docs = _parent_chunk_store.get_documents_by_ids(merge_parent_ids)
    parent_map = {item.get("chunk_id", ""): item for item in parent_docs if item.get("chunk_id")}
    if not parent_map:
        return docs, 0

    # Precompute aggregated score / rerank_score / best rrf_rank across all children of each merged parent.
    parent_aggregates: Dict[str, dict] = {}
    for parent_id, children in groups.items():
        if parent_id not in parent_map:
            continue
        scores = [float(c["score"]) for c in children if c.get("score") is not None]
        rerank_scores = [float(c["rerank_score"]) for c in children if c.get("rerank_score") is not None]
        rrf_ranks = [int(c["rrf_rank"]) for c in children if c.get("rrf_rank") is not None]
        prefixes = [str(c.get("context_prefix") or "").strip() for c in children if c.get("context_prefix")]
        parent_aggregates[parent_id] = {
            "score": max(scores) if scores else 0.0,
            "rerank_score": max(rerank_scores) if rerank_scores else None,
            "rrf_rank": min(rrf_ranks) if rrf_ranks else None,
            "context_prefix": prefixes[0] if prefixes else "",
            "merged_child_count": len(children),
        }

    merged_docs: List[dict] = []
    emitted_parents: set[str] = set()
    merged_count = 0

    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if not parent_id or parent_id not in parent_map:
            merged_docs.append(doc)
            continue

        merged_count += 1
        if parent_id in emitted_parents:
            continue
        emitted_parents.add(parent_id)

        parent_doc = dict(parent_map[parent_id])
        agg = parent_aggregates[parent_id]
        parent_doc["score"] = agg["score"]
        if agg["rerank_score"] is not None:
            parent_doc["rerank_score"] = agg["rerank_score"]
        if agg["rrf_rank"] is not None:
            parent_doc["rrf_rank"] = agg["rrf_rank"]
        if agg["context_prefix"]:
            parent_doc["context_prefix"] = agg["context_prefix"]
        parent_doc["merged_from_children"] = True
        parent_doc["merged_child_count"] = agg["merged_child_count"]
        merged_docs.append(parent_doc)

    deduped: List[dict] = []
    seen = set()
    for item in merged_docs:
        key = item.get("chunk_id") or (item.get("filename"), item.get("page_number"), item.get("text"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    return deduped, merged_count


def _auto_merge_documents(
    docs: List[dict],
    top_k: int,
    *,
    enabled: Optional[bool] = None,
    threshold: Optional[int] = None,
) -> Tuple[List[dict], Dict[str, Any]]:
    use_enabled = AUTO_MERGE_ENABLED if enabled is None else bool(enabled)
    use_threshold = AUTO_MERGE_THRESHOLD if threshold is None else int(threshold)

    if not use_enabled or not docs:
        return docs[:top_k], {
            "auto_merge_enabled": use_enabled,
            "auto_merge_applied": False,
            "auto_merge_threshold": use_threshold,
            "auto_merge_replaced_chunks": 0,
            "auto_merge_steps": 0,
        }

    # 两段自动合并：L3 -> L2，再 L2 -> L1（在截断到 top_k 前对完整候选池聚合，避免兄弟块被提前截断）
    merged_docs, merged_count_l3_l2 = _merge_to_parent_level(docs, threshold=use_threshold)
    merged_docs, merged_count_l2_l1 = _merge_to_parent_level(merged_docs, threshold=use_threshold)

    merged_docs.sort(key=_sort_key_for_doc, reverse=True)
    merged_docs = merged_docs[:top_k]

    replaced_count = merged_count_l3_l2 + merged_count_l2_l1
    return merged_docs, {
        "auto_merge_enabled": use_enabled,
        "auto_merge_applied": replaced_count > 0,
        "auto_merge_threshold": use_threshold,
        "auto_merge_replaced_chunks": replaced_count,
        "auto_merge_steps": int(merged_count_l3_l2 > 0) + int(merged_count_l2_l1 > 0),
    }


def _rerank_documents(
    query: str,
    docs: List[dict],
    top_k: int,
    *,
    enabled: Optional[bool] = None,
    provider: Optional[str] = None,
) -> Tuple[List[dict], Dict[str, Any]]:
    docs_with_rank = [
        {**doc, "rrf_rank": doc.get("rrf_rank") or i} for i, doc in enumerate(docs, 1)
    ]
    return _rerank_service.rerank(
        query=query,
        docs=docs_with_rank,
        top_k=top_k,
        enabled=enabled,
        provider=provider,
    )


def _get_stepback_model():
    global _stepback_model
    if not ARK_API_KEY or not MODEL:
        return None
    if _stepback_model is None:
        _stepback_model = init_chat_model(
            model=MODEL,
            model_provider="openai",
            api_key=ARK_API_KEY,
            base_url=BASE_URL,
            temperature=0.2,
        )
    return _stepback_model


def _generate_step_back_question(query: str) -> str:
    llm = _get_stepback_model()
    if not llm:
        return ""
    prompt = (
        "请将用户的具体问题抽象成更高层次、更概括的‘退步问题’，"
        "用于探寻背后的通用原理或核心概念。只输出退步问题一句话，不要解释。\n"
        f"用户问题：{query}"
    )
    try:
        return (llm.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def _answer_step_back_question(step_back_question: str) -> str:
    llm = _get_stepback_model()
    if not llm or not step_back_question:
        return ""
    prompt = (
        "请简要回答以下退步问题，提供通用原理/背景知识，"
        "控制在120字以内。只输出答案，不要列出推理过程。\n"
        f"退步问题：{step_back_question}"
    )
    try:
        return (llm.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def generate_hypothetical_document(query: str) -> str:
    llm = _get_stepback_model()
    if not llm:
        return ""
    prompt = (
        "请基于用户问题生成一段‘假设性文档’，内容应像真实资料片段，"
        "用于帮助检索相关信息。文档可以包含合理推测，但需与问题语义相关。"
        "只输出文档正文，不要标题或解释。\n"
        f"用户问题：{query}"
    )
    try:
        return (llm.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def step_back_expand(query: str) -> dict:
    step_back_question = _generate_step_back_question(query)
    step_back_answer = _answer_step_back_question(step_back_question)
    if step_back_question or step_back_answer:
        expanded_query = (
            f"{query}\n\n"
            f"退步问题：{step_back_question}\n"
            f"退步问题答案：{step_back_answer}"
        )
    else:
        expanded_query = query
    return {
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "expanded_query": expanded_query,
    }


def _build_retrieve_filter(
    filename_filter: Optional[str] = None,
    kb_id: Optional[str] = None,
) -> tuple[str, Optional[dict]]:
    clauses = [f"chunk_level == {LEAF_RETRIEVE_LEVEL}"]
    params: dict[str, Any] = {}
    if kb_id:
        kb_expr, kb_params = _milvus_manager.build_kb_filter(kb_id)
        clauses.append(kb_expr)
        params.update(kb_params)
    if filename_filter:
        clauses.append("filename == {filename}")
        params["filename"] = filename_filter
    return " and ".join(clauses), (params or None)


def _recall_candidates(
    query: str,
    candidate_k: int,
    *,
    requested_mode: str,
    filter_expr: str,
    filter_params: Optional[dict],
) -> tuple[List[dict], str, bool]:
    native_bm25 = _milvus_manager.supports_native_bm25()

    if requested_mode == "dense":
        dense_embedding = _embedding_service.get_embeddings([query])[0]
        docs = _milvus_manager.dense_retrieve(
            dense_embedding=dense_embedding,
            top_k=candidate_k,
            filter_expr=filter_expr,
            filter_params=filter_params,
        )
        return docs, "dense", native_bm25

    if requested_mode == "bm25":
        sparse_embedding = None if native_bm25 else _embedding_service.get_sparse_embedding(query)
        docs = _milvus_manager.bm25_retrieve(
            query_text=query,
            top_k=candidate_k,
            filter_expr=filter_expr,
            filter_params=filter_params,
            sparse_embedding=sparse_embedding,
        )
        return docs, ("bm25_native" if native_bm25 else "bm25_legacy"), native_bm25

    # Default: hybrid (Dense + Milvus 2.5 Native BM25 / legacy sparse + RRF) with dense fallback
    try:
        dense_embedding = _embedding_service.get_embeddings([query])[0]
        sparse_embedding = None if native_bm25 else _embedding_service.get_sparse_embedding(query)
        docs = _milvus_manager.hybrid_retrieve(
            dense_embedding=dense_embedding,
            sparse_embedding=sparse_embedding,
            top_k=candidate_k,
            filter_expr=filter_expr,
            filter_params=filter_params,
            query_text=query,
        )
        return docs, ("hybrid_native_bm25" if native_bm25 else "hybrid"), native_bm25
    except Exception:
        dense_embedding = _embedding_service.get_embeddings([query])[0]
        docs = _milvus_manager.dense_retrieve(
            dense_embedding=dense_embedding,
            top_k=candidate_k,
            filter_expr=filter_expr,
            filter_params=filter_params,
        )
        return docs, "dense_fallback", native_bm25


def retrieve_documents(
    query: str,
    top_k: int = 5,
    *,
    rerank_query: Optional[str] = None,
    retrieval_mode: Optional[str] = None,
    enable_rerank: Optional[bool] = None,
    enable_auto_merge: Optional[bool] = None,
    rerank_provider: Optional[str] = None,
    candidate_k: Optional[int] = None,
    filename_filter: Optional[str] = None,
    kb_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Corrected industrial RAG retrieval pipeline:
      1. Recall `candidate_k` leaf chunks (L3) via Hybrid (Dense + Milvus 2.5 Native BM25) / Dense / BM25.
      2. Assign initial retrieval rank (`rrf_rank`).
      3. Run Auto-merging (`L3 -> L2 -> L1`) on the full candidate pool so sibling leaves are NOT truncated
         prior to threshold evaluation.
      4. Run Cross-Encoder Rerank on the merged candidates against `rerank_query or query` (ensuring HyDE
         reranks against the true user question and never loses `rerank_score`).
    """
    t0 = time.perf_counter()
    resolved_candidate_k = candidate_k if candidate_k is not None else max(top_k * 4, 20)
    merge_pool_k = max(top_k * 3, 15)
    requested_mode = (retrieval_mode or "hybrid").strip().lower()
    effective_rerank_query = (rerank_query or query or "").strip()
    filter_expr, filter_params = _build_retrieve_filter(filename_filter, kb_id=kb_id)

    try:
        recalled, actual_mode, native_bm25 = _recall_candidates(
            query,
            resolved_candidate_k,
            requested_mode=requested_mode,
            filter_expr=filter_expr,
            filter_params=filter_params,
        )
        recalled_ranked = [{**doc, "rrf_rank": i} for i, doc in enumerate(recalled, 1)]

        # Step 2: Auto-merge BEFORE top-k truncation so sibling leaf chunks merge accurately.
        merged_pool, merge_meta = _auto_merge_documents(
            docs=recalled_ranked,
            top_k=merge_pool_k,
            enabled=enable_auto_merge,
        )

        # Step 3: Cross-Encoder Rerank on merged passages using the true user question.
        final_docs, rerank_meta = _rerank_documents(
            query=effective_rerank_query,
            docs=merged_pool,
            top_k=top_k,
            enabled=enable_rerank,
            provider=rerank_provider,
        )

        contextual_chunks_count = sum(1 for d in final_docs if (d.get("context_prefix") or "").strip())
        meta = {
            **rerank_meta,
            **merge_meta,
            "retrieval_mode": actual_mode,
            "kb_id": kb_id or "default",
            "native_bm25": native_bm25,
            "candidate_k": resolved_candidate_k,
            "leaf_retrieve_level": LEAF_RETRIEVE_LEVEL,
            "rerank_query_used": effective_rerank_query,
            "contextual_chunks_count": contextual_chunks_count,
            "retrieval_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return {"docs": final_docs, "meta": meta}
    except Exception as exc:
        return {
            "docs": [],
            "meta": {
                "rerank_enabled": enable_rerank is not False,
                "rerank_applied": False,
                "rerank_provider": _rerank_service.resolve_provider(rerank_provider),
                "rerank_model": None,
                "rerank_endpoint": "",
                "rerank_error": f"retrieve_failed: {exc}",
                "retrieval_mode": "failed",
                "native_bm25": False,
                "candidate_k": resolved_candidate_k,
                "leaf_retrieve_level": LEAF_RETRIEVE_LEVEL,
                "auto_merge_enabled": AUTO_MERGE_ENABLED if enable_auto_merge is None else bool(enable_auto_merge),
                "auto_merge_applied": False,
                "auto_merge_threshold": AUTO_MERGE_THRESHOLD,
                "auto_merge_replaced_chunks": 0,
                "auto_merge_steps": 0,
                "candidate_count": 0,
                "contextual_chunks_count": 0,
                "retrieval_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }
