"""文档向量化并写入 Milvus - 支持 Contextual Retrieval + Milvus 2.5 原生中文 BM25"""

from __future__ import annotations

from typing import Callable, Optional

from rag.contextual_enrichment import build_indexed_text
from rag.embedding import EmbeddingService, embedding_service as _default_embedding_service
from rag.milvus_client import MilvusManager

_MAX_TEXT_CHARS = 5800
_MAX_PREFIX_CHARS = 1900
_MAX_INDEXED_CHARS = 8000


def _truncate_utf8(value: str, max_bytes: int) -> str:
    """Safely truncate text by UTF-8 byte length so Milvus VARCHAR limits are never exceeded."""
    text = str(value or "")
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


class MilvusWriter:
    """文档向量化并写入 Milvus 服务：原生支持 Milvus 2.5 BM25 Function 与上下文增强文本。"""

    def __init__(self, embedding_service: EmbeddingService = None, milvus_manager: MilvusManager = None):
        self.embedding_service = embedding_service or _default_embedding_service
        self.milvus_manager = milvus_manager or MilvusManager()

    def write_documents(
        self,
        documents: list[dict],
        batch_size: int = 50,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ):
        """
        批量写入文档到 Milvus。
        - 当集合启用 Milvus 2.5 原生 BM25 时：仅需写入 dense_embedding + indexed_text，
          Milvus 服务端自动运行 Jieba Analyzer 与 FunctionType.BM25 生成 sparse_embedding。
        - 当运行在旧版 Schema 集合时：回退到应用层 BM25 稀疏向量写入。
        """
        if not documents:
            return

        self.milvus_manager.init_collection()
        use_native_bm25 = self.milvus_manager.supports_native_bm25()

        if not use_native_bm25:
            all_texts = [doc.get("indexed_text") or doc["text"] for doc in documents]
            self.embedding_service.increment_add_documents(all_texts)

        total = len(documents)
        written = 0

        for i in range(0, total, batch_size):
            batch = documents[i : i + batch_size]
            embed_inputs = [
                _truncate_utf8(
                    doc.get("indexed_text")
                    or build_indexed_text(doc.get("text", ""), doc.get("context_prefix", "")),
                    _MAX_INDEXED_CHARS,
                )
                for doc in batch
            ]

            if use_native_bm25:
                dense_embeddings = self.embedding_service.get_embeddings(embed_inputs)
                insert_data = [
                    {
                        "dense_embedding": dense_emb,
                        "text": _truncate_utf8(doc.get("text", ""), _MAX_TEXT_CHARS),
                        "context_prefix": _truncate_utf8(doc.get("context_prefix", ""), _MAX_PREFIX_CHARS),
                        "indexed_text": indexed_text,
                        "kb_id": _truncate_utf8(doc.get("kb_id") or "default", 64),
                        "filename": _truncate_utf8(doc.get("filename", ""), 250),
                        "file_type": _truncate_utf8(doc.get("file_type", ""), 48),
                        "file_path": _truncate_utf8(doc.get("file_path", ""), 1000),
                        "page_number": int(doc.get("page_number", 0) or 0),
                        "chunk_idx": int(doc.get("chunk_idx", 0) or 0),
                        "chunk_id": _truncate_utf8(doc.get("chunk_id", ""), 500),
                        "parent_chunk_id": _truncate_utf8(doc.get("parent_chunk_id", ""), 500),
                        "root_chunk_id": _truncate_utf8(doc.get("root_chunk_id", ""), 500),
                        "chunk_level": int(doc.get("chunk_level", 0) or 0),
                    }
                    for doc, dense_emb, indexed_text in zip(batch, dense_embeddings, embed_inputs)
                ]
            else:
                dense_embeddings, sparse_embeddings = self.embedding_service.get_all_embeddings(embed_inputs)
                insert_data = [
                    {
                        "dense_embedding": dense_emb,
                        "sparse_embedding": sparse_emb,
                        "text": _truncate_utf8(doc.get("text", ""), 1950),
                        "kb_id": _truncate_utf8(doc.get("kb_id") or "default", 64),
                        "filename": _truncate_utf8(doc.get("filename", ""), 250),
                        "file_type": _truncate_utf8(doc.get("file_type", ""), 48),
                        "file_path": _truncate_utf8(doc.get("file_path", ""), 1000),
                        "page_number": int(doc.get("page_number", 0) or 0),
                        "chunk_idx": int(doc.get("chunk_idx", 0) or 0),
                        "chunk_id": _truncate_utf8(doc.get("chunk_id", ""), 500),
                        "parent_chunk_id": _truncate_utf8(doc.get("parent_chunk_id", ""), 500),
                        "root_chunk_id": _truncate_utf8(doc.get("root_chunk_id", ""), 500),
                        "chunk_level": int(doc.get("chunk_level", 0) or 0),
                    }
                    for doc, dense_emb, sparse_emb in zip(batch, dense_embeddings, sparse_embeddings)
                ]

            self.milvus_manager.insert(insert_data)
            written += len(batch)
            if progress_callback:
                progress_callback(written, total)

        try:
            self.milvus_manager.flush()
        except Exception:
            pass
