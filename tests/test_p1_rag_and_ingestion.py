"""P1 regression tests: Contextual Retrieval, Rerank/Auto-merge order, HyDE rerank query, Async Ingestion, Context Engineering."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import chat_attachments as attachments_module
import contextual_enrichment as ctx_module
import rag_pipeline as rag_pipeline_module
import rag_utils as rag_utils_module
import reranker as reranker_module
from embedding import EmbeddingService


def test_embedding_service_is_lazy_and_preserves_numbers_and_identifiers(tmp_path):
    """Instantiating EmbeddingService must not eagerly load HF weights, and tokenizer must keep numbers/models."""
    svc = EmbeddingService(state_path=tmp_path / "bm25.json")
    assert svc._embedder is None

    tokens = svc.tokenize("2026年 ST-Decoupled IES-Former 使用 bge-m3 误差404 lr=0.0003")
    assert "2026" in tokens
    assert "404" in tokens
    assert "bge-m3" in tokens
    assert "bge" in tokens
    assert "m3" in tokens
    assert "0.0003" in tokens
    assert "误" in tokens


def test_contextual_enrichment_heuristic_and_llm_with_fallback():
    """Contextual Retrieval must enrich L3 leaf chunks cleanly in both heuristic and LLM modes."""
    sample_docs = [
        {
            "filename": "ies_paper.pdf",
            "file_type": "PDF",
            "page_number": 0,
            "chunk_id": "ies_paper.pdf::p0::l1::0",
            "parent_chunk_id": "",
            "root_chunk_id": "ies_paper.pdf::p0::l1::0",
            "chunk_level": 1,
            "text": "基于物理信息门控的时空解耦 Transformer\n1. 引言\n本文提出 ST-Decoupled IES-Former 用于多能源负荷预测。",
        },
        {
            "filename": "ies_paper.pdf",
            "file_type": "PDF",
            "page_number": 0,
            "chunk_id": "ies_paper.pdf::p0::l2::0",
            "parent_chunk_id": "ies_paper.pdf::p0::l1::0",
            "root_chunk_id": "ies_paper.pdf::p0::l1::0",
            "chunk_level": 2,
            "text": "物理信息门控权重：电负荷 0.25-0.35，冷负荷 0.35-0.45，热负荷 0.55-0.75。",
        },
        {
            "filename": "ies_paper.pdf",
            "file_type": "PDF",
            "page_number": 0,
            "chunk_id": "ies_paper.pdf::p0::l3::0",
            "parent_chunk_id": "ies_paper.pdf::p0::l2::0",
            "root_chunk_id": "ies_paper.pdf::p0::l1::0",
            "chunk_level": 3,
            "text": "热负荷：0.55-0.75（强依赖）。",
        },
    ]

    # Heuristic mode
    heuristic_out = ctx_module.enrich_chunks_with_context(sample_docs, enabled=True, mode="heuristic")
    assert heuristic_out[0]["context_prefix"] == ""
    assert heuristic_out[1]["context_prefix"] == ""
    assert heuristic_out[2]["context_prefix"].startswith("[上下文]")
    assert "ies_paper.pdf" in heuristic_out[2]["context_prefix"]
    assert "物理信息门控权重" in heuristic_out[2]["indexed_text"]
    assert heuristic_out[2]["text"] == "热负荷：0.55-0.75（强依赖）。"

    # LLM mode + per-chunk fallback on failure
    class _FlakyLLM:
        def __init__(self, fail=False):
            self.fail = fail

        def invoke(self, prompt):
            if self.fail:
                raise RuntimeError("upstream timeout")
            return SimpleNamespace(content="该片段说明 ST-Decoupled IES-Former 中热负荷对温度外生变量的强依赖门控权重。")

    llm_out = ctx_module.enrich_chunks_with_context(
        sample_docs, enabled=True, mode="llm", llm=_FlakyLLM(fail=False)
    )
    assert "ST-Decoupled IES-Former" in llm_out[2]["context_prefix"]

    fallback_out = ctx_module.enrich_chunks_with_context(
        sample_docs, enabled=True, mode="llm", llm=_FlakyLLM(fail=True)
    )
    assert fallback_out[2]["context_prefix"].startswith("[上下文]")
    assert "ies_paper.pdf" in fallback_out[2]["context_prefix"]

    # Disabled mode
    off_out = ctx_module.enrich_chunks_with_context(sample_docs, enabled=False)
    assert off_out[2]["context_prefix"] == ""
    assert off_out[2]["indexed_text"] == off_out[2]["text"]


def test_auto_merge_runs_before_rerank_and_preserves_rerank_order(monkeypatch):
    """Sibling leaves beyond top_k must merge into their parent BEFORE rerank, and rerank scores must govern final order."""
    # 6 recalled leaves; leaf_1 (rank 1) and leaf_6 (rank 6) share parent P_A.
    # Under the old broken pipeline (rerank top_k=2 -> auto-merge), leaf_6 was dropped before merge AND rerank_score was discarded!
    recalled_leaves = [
        {"chunk_id": "L3_1", "parent_chunk_id": "P_A", "filename": "a.pdf", "page_number": 1, "text": "leaf A1", "score": 0.90},
        {"chunk_id": "L3_2", "parent_chunk_id": "P_B", "filename": "a.pdf", "page_number": 2, "text": "noise B", "score": 0.85},
        {"chunk_id": "L3_3", "parent_chunk_id": "P_C", "filename": "a.pdf", "page_number": 3, "text": "noise C", "score": 0.80},
        {"chunk_id": "L3_4", "parent_chunk_id": "P_D", "filename": "a.pdf", "page_number": 4, "text": "leaf D (high rerank)", "score": 0.50},
        {"chunk_id": "L3_5", "parent_chunk_id": "P_E", "filename": "a.pdf", "page_number": 5, "text": "noise E", "score": 0.45},
        {"chunk_id": "L3_6", "parent_chunk_id": "P_A", "filename": "a.pdf", "page_number": 1, "text": "leaf A2", "score": 0.40},
    ]

    monkeypatch.setattr(
        rag_utils_module,
        "_recall_candidates",
        lambda query, candidate_k, **kw: (recalled_leaves, "hybrid_native_bm25", True),
    )
    monkeypatch.setattr(
        rag_utils_module._parent_chunk_store,
        "get_documents_by_ids",
        lambda ids: [
            {
                "chunk_id": "P_A",
                "parent_chunk_id": "",
                "filename": "a.pdf",
                "page_number": 1,
                "text": "MERGED PARENT A (leaf A1 + leaf A2)",
                "chunk_level": 2,
            }
        ]
        if "P_A" in ids
        else [],
    )

    seen_rerank_inputs = []

    def _fake_rerank(query, docs, top_k=5, **kw):
        seen_rerank_inputs.append((query, [d["chunk_id"] for d in docs]))
        scored = []
        for d in docs:
            item = dict(d)
            if item["chunk_id"] == "L3_4":
                item["rerank_score"] = 0.98
            elif item["chunk_id"] == "P_A":
                item["rerank_score"] = 0.92
            else:
                item["rerank_score"] = 0.10
            scored.append(item)
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k], {
            "rerank_enabled": True,
            "rerank_applied": True,
            "rerank_provider": "local",
            "rerank_model": "mock-ce",
            "rerank_endpoint": "local://mock",
            "rerank_error": None,
            "candidate_count": len(docs),
            "rerank_latency_ms": 5.0,
        }

    monkeypatch.setattr(rag_utils_module._rerank_service, "rerank", _fake_rerank)

    result = rag_utils_module.retrieve_documents(
        query="expanded query",
        top_k=2,
        rerank_query="original user question",
        enable_auto_merge=True,
        enable_rerank=True,
    )

    # Reranker must receive the already-merged P_A (not raw L3_1/L3_6) AND must receive rerank_query!
    assert len(seen_rerank_inputs) == 1
    assert seen_rerank_inputs[0][0] == "original user question"
    assert "P_A" in seen_rerank_inputs[0][1]
    assert "L3_1" not in seen_rerank_inputs[0][1]

    # Final output ordered strictly by rerank_score: L3_4 (0.98) then P_A (0.92), NOT old RRF score!
    docs = result["docs"]
    assert [d["chunk_id"] for d in docs] == ["L3_4", "P_A"]
    assert docs[0]["rerank_score"] == 0.98
    assert docs[1]["rerank_score"] == 0.92
    assert docs[1]["merged_from_children"] is True
    assert docs[1]["merged_child_count"] == 2
    assert result["meta"]["auto_merge_applied"] is True
    assert result["meta"]["rerank_applied"] is True


def test_hyde_expanded_retrieval_reranks_with_original_question(monkeypatch):
    """HyDE retrieval must search with hypothetical_doc but rerank with the original user question."""
    captured = []

    def _fake_retrieve(query, top_k=5, **kwargs):
        captured.append({"query": query, "rerank_query": kwargs.get("rerank_query")})
        return {
            "docs": [
                {
                    "chunk_id": "c1",
                    "filename": "ies_paper_cn.pdf",
                    "page_number": 4,
                    "text": "AdamW lr=0.0003",
                    "score": 0.7,
                    "rerank_score": 0.95,
                }
            ],
            "meta": {"rerank_applied": True, "rerank_enabled": True, "rerank_provider": "local"},
        }

    monkeypatch.setattr(rag_pipeline_module, "retrieve_documents", _fake_retrieve)

    out = rag_pipeline_module.retrieve_expanded(
        {
            "question": "实验使用的优化器和学习率是多少？",
            "query": "实验使用的优化器和学习率是多少？",
            "context": "",
            "docs": [],
            "route": "rewrite_question",
            "expansion_type": "hyde",
            "expanded_query": "",
            "step_back_question": "",
            "step_back_answer": "",
            "hypothetical_doc": "这是一段关于深度学习训练配置的假设性文档...",
            "rag_trace": {},
            "retrieval_overrides": None,
        }
    )

    assert len(captured) == 1
    assert captured[0]["query"].startswith("这是一段关于深度学习")
    assert captured[0]["rerank_query"] == "实验使用的优化器和学习率是多少？"
    assert len(out["docs"]) == 1


def test_reranker_auto_fallback_from_jina_to_local(monkeypatch):
    """When Jina API fails in auto mode, RerankService must fall back cleanly to local CrossEncoder."""
    svc = reranker_module.RerankService()
    monkeypatch.setattr(reranker_module, "RERANK_PROVIDER", "auto")
    monkeypatch.setattr(reranker_module, "RERANK_MODEL", "jina-reranker-v3")
    monkeypatch.setattr(reranker_module, "RERANK_API_KEY", "fake-key")
    monkeypatch.setattr(reranker_module, "RERANK_BINDING_HOST", "https://api.jina.ai/v1/rerank")

    monkeypatch.setattr(
        reranker_module.requests,
        "post",
        lambda *a, **kw: (_ for _ in ()).throw(reranker_module.requests.ConnectionError("jina down")),
    )

    class _MockCE:
        def predict(self, pairs):
            return [-2.0, 3.0]

    monkeypatch.setattr(svc, "_get_local_cross_encoder", lambda m, d: _MockCE())

    docs = [
        {"chunk_id": "d1", "text": "irrelevant", "score": 0.9},
        {"chunk_id": "d2", "text": "relevant", "score": 0.4},
    ]
    ranked, meta = svc.rerank("query", docs, top_k=2, provider="auto")

    assert [d["chunk_id"] for d in ranked] == ["d2", "d1"]
    assert 0.9 < ranked[0]["rerank_score"] < 1.0
    assert meta["rerank_applied"] is True
    assert meta["rerank_provider"] == "local"
    assert "jina" in meta.get("rerank_fallback_from", "")


def test_dynamic_historical_attachment_context_pruning():
    """Old large attachments must be compressed when unrelated and selectively excerpted when queried."""
    big_filler = ("无关日志行：系统心跳正常，内存使用率正常。\n" * 350)
    target_section = "核心故障定位：订单服务在 2026-12-18 触发了 ERR_DB_POOL_9042 连接池耗尽异常，建议将 max_overflow 调至 40。\n"
    full_attachment = big_filler + target_section + big_filler

    _, stored_history = attachments_module.build_chat_user_payload(
        "请帮我保存这份线上排查日志",
        [
            {
                "filename": "prod_incident.log",
                "content_type": "text/plain",
                "summary": f"已提取 {len(full_attachment)} 字",
                "extracted_text": full_attachment,
            }
        ],
    )
    assert len(stored_history) > 10000

    # 1. Unrelated follow-up turn -> huge token savings (>90% reduction!)
    pruned_unrelated = attachments_module.compact_historical_attachment_message(
        stored_history,
        current_query="明天北京天气怎么样？",
        max_total_chars=1800,
    )
    assert len(pruned_unrelated) < 600
    assert "prod_incident.log" in pruned_unrelated
    assert "omitted to save context window" in pruned_unrelated

    # 2. Relevant follow-up turn -> retrieves ONLY the matching target section within budget!
    pruned_relevant = attachments_module.compact_historical_attachment_message(
        stored_history,
        current_query="刚才日志里 ERR_DB_POOL_9042 异常的建议配置是什么？",
        max_total_chars=1800,
    )
    assert len(pruned_relevant) < 2300
    assert "ERR_DB_POOL_9042" in pruned_relevant
    assert "max_overflow" in pruned_relevant


def test_async_document_ingestion_queue_and_status_polling(isolated_db, monkeypatch, tmp_path: Path):
    """POST /documents/upload must enqueue non-blocking background job and expose live progress via /documents/jobs."""
    import api as api_module
    import app as app_module
    import ingestion as ingestion_module
    from auth import require_admin

    monkeypatch.setattr(ingestion_module, "SessionLocal", isolated_db["SessionLocal"])
    monkeypatch.setattr(app_module, "init_db", lambda: None)
    monkeypatch.setattr(api_module, "UPLOAD_DIR", tmp_path)

    written_leaves = []
    written_parents = []

    class _FakeLoader:
        def load_document(self, path, filename):
            return [
                {
                    "filename": filename,
                    "file_type": "PDF",
                    "file_path": path,
                    "page_number": 0,
                    "chunk_id": f"{filename}::p0::l1::0",
                    "parent_chunk_id": "",
                    "root_chunk_id": f"{filename}::p0::l1::0",
                    "chunk_level": 1,
                    "chunk_idx": 0,
                    "text": "测试文档总览与核心架构",
                },
                {
                    "filename": filename,
                    "file_type": "PDF",
                    "file_path": path,
                    "page_number": 0,
                    "chunk_id": f"{filename}::p0::l3::0",
                    "parent_chunk_id": f"{filename}::p0::l1::0",
                    "root_chunk_id": f"{filename}::p0::l1::0",
                    "chunk_level": 3,
                    "chunk_idx": 1,
                    "text": "异步入库队列避免阻塞 FastAPI 事件循环。",
                },
            ]

    class _FakeParentStore:
        def delete_by_filename(self, filename):
            return 0

        def upsert_documents(self, docs):
            written_parents.extend(docs)
            return len(docs)

    class _FakeMilvusMgr:
        def init_collection(self):
            return None

        def supports_native_bm25(self):
            return True

        def delete_by_filename(self, filename):
            return {"delete_count": 0}

    class _FakeMilvusWriter:
        def write_documents(self, docs, progress_callback=None):
            written_leaves.extend(docs)
            if progress_callback:
                progress_callback(len(docs), len(docs))

    test_service = ingestion_module.DocumentIngestionService(
        loader=_FakeLoader(),
        parent_chunk_store=_FakeParentStore(),
        milvus_manager=_FakeMilvusMgr(),
        milvus_writer=_FakeMilvusWriter(),
        max_workers=1,
    )
    monkeypatch.setattr(api_module, "ingestion_service", test_service)
    monkeypatch.setattr(ctx_module, "CONTEXTUAL_RETRIEVAL_MODE", "heuristic")

    from auth import get_current_user

    test_app = app_module.create_app()
    admin_stub = SimpleNamespace(username="admin_tester", role="admin")
    test_app.dependency_overrides[require_admin] = lambda: admin_stub
    test_app.dependency_overrides[get_current_user] = lambda: admin_stub

    try:
        with TestClient(test_app) as client:
            resp = client.post(
                "/documents/upload",
                files={"file": ("async_guide.pdf", b"%PDF-1.4 mock content", "application/pdf")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["job_id"]
            assert body["status"] == "queued"
            assert len(body["file_hash"]) == 64

            # Poll until background job completes
            final_job = None
            for _ in range(40):
                poll = client.get(f"/documents/jobs/{body['job_id']}")
                assert poll.status_code == 200
                final_job = poll.json()
                if final_job["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.05)

            assert final_job is not None
            assert final_job["status"] == "completed", final_job
            assert final_job["progress"] == 100
            assert final_job["leaf_chunks"] == 1
            assert final_job["parent_chunks"] == 1
            assert final_job["contextual_enabled"] is True

            # Verify Contextual Retrieval enriched the leaf chunk before writing
            assert len(written_leaves) == 1
            assert written_leaves[0]["context_prefix"].startswith("[上下文]")
            assert len(written_parents) == 1

            # Verify job list endpoint
            jobs_resp = client.get("/documents/jobs")
            assert jobs_resp.status_code == 200
            assert any(j["job_id"] == body["job_id"] for j in jobs_resp.json()["jobs"])
    finally:
        test_service.shutdown(wait=True)
