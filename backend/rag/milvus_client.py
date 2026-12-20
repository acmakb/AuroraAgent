"""Milvus 客户端 - 支持 Milvus 2.5 原生中文 BM25 全文检索、混合检索与参数化安全过滤"""

from __future__ import annotations

import os
import threading
from typing import Optional

from dotenv import load_dotenv
from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, RRFRanker

load_dotenv()

# Milvus 单次 query 的 limit 上限（超出会报 invalid max query result window）
QUERY_MAX_LIMIT = 16384

_RETRIEVE_OUTPUT_FIELDS = [
    "text",
    "context_prefix",
    "filename",
    "file_type",
    "page_number",
    "chunk_id",
    "parent_chunk_id",
    "root_chunk_id",
    "chunk_level",
    "chunk_idx",
    "kb_id",
]

_LEGACY_OUTPUT_FIELDS = [
    "text",
    "filename",
    "file_type",
    "page_number",
    "chunk_id",
    "parent_chunk_id",
    "root_chunk_id",
    "chunk_level",
    "chunk_idx",
]


class MilvusManager:
    """Milvus 连接与集合管理：原生支持 Milvus 2.5 FunctionType.BM25 (Chinese Jieba) 与混合检索。"""

    def __init__(self, collection_name: Optional[str] = None):
        self.host = os.getenv("MILVUS_HOST", "localhost")
        self.port = os.getenv("MILVUS_PORT", "19530")
        self.collection_name = collection_name or os.getenv("MILVUS_COLLECTION", "embeddings_collection")
        self.uri = f"http://{self.host}:{self.port}"
        self.connect_timeout = float(os.getenv("MILVUS_CONNECT_TIMEOUT", "5.0"))
        self.bm25_analyzer_type = os.getenv("MILVUS_BM25_ANALYZER", "chinese").strip() or "chinese"
        self.client = None
        self._client_lock = threading.Lock()
        self._native_bm25_cached: Optional[bool] = None

    def _get_client(self) -> MilvusClient:
        if self.client is None:
            self.client = MilvusClient(uri=self.uri, timeout=self.connect_timeout)
        return self.client

    def _close_client(self) -> None:
        client = self.client
        self.client = None
        if client is None:
            return
        try:
            client.close()
        except Exception:
            pass

    @staticmethod
    def _should_reconnect(exc: Exception) -> bool:
        message = str(exc).lower()
        if isinstance(exc, AttributeError) and "nonetype" in message:
            return True
        reconnect_markers = (
            "closed channel",
            "channel is closed",
            "cannot invoke rpc on closed channel",
            "failed to connect",
            "connection refused",
        )
        return any(marker in message for marker in reconnect_markers)

    def _reconnect_client(self) -> MilvusClient:
        with self._client_lock:
            self._close_client()
            self.client = MilvusClient(uri=self.uri, timeout=self.connect_timeout)
            self._native_bm25_cached = None
            return self.client

    def _run_with_reconnect(self, action):
        try:
            return action(self._get_client())
        except Exception as exc:
            if not self._should_reconnect(exc):
                raise
            client = self._reconnect_client()
            return action(client)

    @staticmethod
    def _extract_hit_fields(hit: dict) -> dict:
        """Unpack PyMilvus hit dict consistently across search() and hybrid_search()."""
        entity = hit.get("entity")
        payload = entity if isinstance(entity, dict) else hit
        return {
            "id": hit.get("id"),
            "text": payload.get("text", ""),
            "context_prefix": payload.get("context_prefix", ""),
            "filename": payload.get("filename", ""),
            "file_type": payload.get("file_type", ""),
            "page_number": payload.get("page_number", 0),
            "chunk_id": payload.get("chunk_id", ""),
            "parent_chunk_id": payload.get("parent_chunk_id", ""),
            "root_chunk_id": payload.get("root_chunk_id", ""),
            "chunk_level": payload.get("chunk_level", 0),
            "chunk_idx": payload.get("chunk_idx", 0),
            "kb_id": payload.get("kb_id") or "default",
            "score": float(hit.get("distance", 0.0) or 0.0),
        }

    def has_explicit_kb_field(self) -> bool:
        """Check whether `kb_id` is a first-class schema field (vs dynamic field on legacy collections)."""
        def _check(client: MilvusClient) -> bool:
            if not hasattr(client, "has_collection") or not hasattr(client, "describe_collection"):
                return True
            if not client.has_collection(self.collection_name):
                return True
            desc = client.describe_collection(self.collection_name) or {}
            return any(f.get("name") == "kb_id" for f in (desc.get("fields") or []))

        return bool(self._run_with_reconnect(_check))

    def build_kb_filter(self, kb_id: Optional[str]) -> tuple[str, dict]:
        """Build a parameterized tenant isolation filter expression for `kb_id`."""
        resolved = (kb_id or "default").strip() or "default"
        if resolved == "default" and not self.has_explicit_kb_field():
            return "((kb_id == {kb_id}) or (not exists kb_id))", {"kb_id": resolved}
        return "kb_id == {kb_id}", {"kb_id": resolved}

    def supports_native_bm25(self, refresh: bool = False) -> bool:
        """Detect whether the active collection uses Milvus 2.5 native FunctionType.BM25."""
        if not refresh and self._native_bm25_cached is not None:
            return self._native_bm25_cached

        def _inspect(client: MilvusClient) -> bool:
            if not hasattr(client, "has_collection") or not hasattr(client, "describe_collection"):
                return True
            if not client.has_collection(self.collection_name):
                return True  # Newly created collections always use native BM25 schema.
            desc = client.describe_collection(self.collection_name) or {}
            functions = desc.get("functions") or []
            field_names = {f.get("name") for f in (desc.get("fields") or [])}
            has_bm25_fn = any(
                str(fn.get("type", "")).upper().endswith("BM25")
                or fn.get("type") == FunctionType.BM25
                for fn in functions
            )
            return has_bm25_fn and "indexed_text" in field_names

        result = bool(self._run_with_reconnect(_inspect))
        self._native_bm25_cached = result
        return result

    def _active_output_fields(self) -> list[str]:
        return list(_RETRIEVE_OUTPUT_FIELDS if self.supports_native_bm25() else _LEGACY_OUTPUT_FIELDS)

    def init_collection(self, dense_dim: int | None = None):
        """
        初始化 Milvus 2.5 集合：
        - 稠密向量：FLOAT_VECTOR (HNSW, IP)
        - 原生全文检索稀疏向量：indexed_text (Chinese Jieba Analyzer) -> FunctionType.BM25 -> sparse_embedding
        - 上下文增强字段：context_prefix + indexed_text（与原始 text 分离存储）
        """
        if dense_dim is None:
            dense_dim = int(os.getenv("DENSE_EMBEDDING_DIM", "1024"))

        def _init(client: MilvusClient):
            if not client.has_collection(self.collection_name):
                schema = client.create_schema(auto_id=True, enable_dynamic_field=True)

                schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
                schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=dense_dim)
                schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)

                # Raw chunk text (clean display / citation) and contextualized BM25-analyzed text
                schema.add_field("text", DataType.VARCHAR, max_length=6000)
                schema.add_field("context_prefix", DataType.VARCHAR, max_length=2000)
                schema.add_field(
                    "indexed_text",
                    DataType.VARCHAR,
                    max_length=8192,
                    enable_analyzer=True,
                    analyzer_params={"type": self.bm25_analyzer_type},
                )

                # Metadata & 3-level Auto-merging hierarchy + Multi-KB tenant isolation
                schema.add_field("kb_id", DataType.VARCHAR, max_length=64, default_value="default")
                schema.add_field("filename", DataType.VARCHAR, max_length=255)
                schema.add_field("file_type", DataType.VARCHAR, max_length=50)
                schema.add_field("file_path", DataType.VARCHAR, max_length=1024)
                schema.add_field("page_number", DataType.INT64)
                schema.add_field("chunk_idx", DataType.INT64)
                schema.add_field("chunk_id", DataType.VARCHAR, max_length=512)
                schema.add_field("parent_chunk_id", DataType.VARCHAR, max_length=512)
                schema.add_field("root_chunk_id", DataType.VARCHAR, max_length=512)
                schema.add_field("chunk_level", DataType.INT64)

                # Milvus 2.5 native server-side BM25 function (Jieba tokenizer + distributed IDF)
                schema.add_function(
                    Function(
                        name="aurora_chinese_bm25",
                        function_type=FunctionType.BM25,
                        input_field_names=["indexed_text"],
                        output_field_names=["sparse_embedding"],
                    )
                )

                index_params = client.prepare_index_params()
                index_params.add_index(
                    field_name="dense_embedding",
                    index_type="HNSW",
                    metric_type="IP",
                    params={"M": 16, "efConstruction": 256},
                )
                index_params.add_index(
                    field_name="sparse_embedding",
                    index_type="SPARSE_INVERTED_INDEX",
                    metric_type="BM25",
                    params={
                        "inverted_index_algo": "DAAT_MAXSCORE",
                        "bm25_k1": 1.2,
                        "bm25_b": 0.75,
                    },
                )

                client.create_collection(
                    collection_name=self.collection_name,
                    schema=schema,
                    index_params=index_params,
                )
                self._native_bm25_cached = True

        self._run_with_reconnect(_init)
        self.supports_native_bm25(refresh=True)

    def recreate_collection(self, dense_dim: int | None = None):
        """重建集合以升级到 Milvus 2.5 原生 BM25 + Contextual Retrieval Schema。"""
        self.drop_collection()
        self._native_bm25_cached = None
        self.init_collection(dense_dim=dense_dim)

    def insert(self, data: list[dict]):
        """插入数据到 Milvus"""
        return self._run_with_reconnect(lambda client: client.insert(self.collection_name, data))

    def flush(self):
        """强制刷盘，确保新写入文档立刻参与检索与统计。"""
        return self._run_with_reconnect(lambda client: client.flush(self.collection_name))

    def query(
        self,
        filter_expr: str = "",
        output_fields: list[str] = None,
        limit: int = 10000,
        offset: int = 0,
        filter_params: dict | None = None,
    ):
        """查询数据。limit 不宜超过 QUERY_MAX_LIMIT，支持参数化 filter_params 防止表达式注入。"""
        kwargs = {"filter_params": filter_params} if filter_params else {}
        return self._run_with_reconnect(
            lambda client: client.query(
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=output_fields or ["filename", "file_type"],
                limit=min(limit, QUERY_MAX_LIMIT),
                offset=offset,
                **kwargs,
            )
        )

    def query_all(
        self,
        filter_expr: str = "",
        output_fields: list[str] | None = None,
        filter_params: dict | None = None,
    ) -> list:
        """分页拉取匹配 filter 的全部行，避免单次 limit 超过服务端窗口。"""
        fields = output_fields or ["filename", "file_type"]
        kwargs = {"filter_params": filter_params} if filter_params else {}
        out: list = []
        offset = 0
        while True:
            batch = self._run_with_reconnect(
                lambda client: client.query(
                    collection_name=self.collection_name,
                    filter=filter_expr,
                    output_fields=fields,
                    limit=QUERY_MAX_LIMIT,
                    offset=offset,
                    **kwargs,
                )
            )
            if not batch:
                break
            out.extend(batch)
            if len(batch) < QUERY_MAX_LIMIT:
                break
            offset += len(batch)
        return out

    def query_by_filename(
        self,
        filename: str,
        output_fields: list[str] | None = None,
        kb_id: Optional[str] = None,
    ) -> list:
        """使用参数化过滤表达式按文件名（及可选 kb_id）安全查询分块。"""
        if kb_id:
            kb_expr, kb_params = self.build_kb_filter(kb_id)
            return self.query_all(
                filter_expr=f"filename == {{filename}} and {kb_expr}",
                filter_params={"filename": filename, **kb_params},
                output_fields=output_fields,
            )
        return self.query_all(
            filter_expr="filename == {filename}",
            filter_params={"filename": filename},
            output_fields=output_fields,
        )

    def query_by_kb(
        self,
        kb_id: str = "default",
        output_fields: list[str] | None = None,
    ) -> list:
        """按知识库 ID 安全分页拉取分块。"""
        kb_expr, kb_params = self.build_kb_filter(kb_id)
        return self.query_all(
            filter_expr=kb_expr,
            filter_params=kb_params,
            output_fields=output_fields or ["filename", "file_type", "kb_id"],
        )

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict]:
        """根据 chunk_id 批量参数化查询分块（用于 Auto-merging 拉取父块）。"""
        ids = [item for item in chunk_ids if item]
        if not ids:
            return []
        return self.query(
            filter_expr="chunk_id in {chunk_ids}",
            filter_params={"chunk_ids": ids},
            output_fields=self._active_output_fields(),
            limit=len(ids),
        )

    def bm25_retrieve(
        self,
        query_text: str,
        top_k: int = 5,
        filter_expr: str = "",
        filter_params: dict | None = None,
        sparse_embedding: dict | None = None,
    ) -> list[dict]:
        """纯 BM25 稀疏检索（优先使用 Milvus 2.5 原生全文检索，兼容旧稀疏向量）。"""
        native = self.supports_native_bm25()
        output_fields = self._active_output_fields()
        kwargs = {"filter_params": filter_params} if filter_params else {}

        if native:
            data = [query_text]
            search_params = {"metric_type": "BM25", "params": {"drop_ratio_search": 0.2}}
        else:
            if not sparse_embedding:
                return []
            data = [sparse_embedding]
            search_params = {"metric_type": "IP", "params": {"drop_ratio_search": 0.2}}

        results = self._run_with_reconnect(
            lambda client: client.search(
                collection_name=self.collection_name,
                data=data,
                anns_field="sparse_embedding",
                search_params=search_params,
                limit=top_k,
                output_fields=output_fields,
                filter=filter_expr,
                **kwargs,
            )
        )

        formatted_results = []
        for hits in results:
            for hit in hits:
                formatted_results.append(self._extract_hit_fields(hit))
        return formatted_results

    def hybrid_retrieve(
        self,
        dense_embedding: list[float],
        sparse_embedding: dict | None = None,
        top_k: int = 5,
        rrf_k: int = 60,
        filter_expr: str = "",
        filter_params: dict | None = None,
        query_text: str | None = None,
    ) -> list[dict]:
        """
        混合检索 - 使用 RRF 融合稠密向量与 BM25 全文/稀疏检索结果。
        当集合启用 Milvus 2.5 原生 BM25 时，直接向服务端传原始 query_text 触发 Jieba 分词与 BM25 打分。
        """
        native = self.supports_native_bm25()
        output_fields = self._active_output_fields()
        req_kwargs = {"expr_params": filter_params} if filter_params else {}

        dense_search = AnnSearchRequest(
            data=[dense_embedding],
            anns_field="dense_embedding",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=max(top_k * 2, 20),
            expr=filter_expr,
            **req_kwargs,
        )

        if native:
            if not (query_text or "").strip():
                return self.dense_retrieve(
                    dense_embedding=dense_embedding,
                    top_k=top_k,
                    filter_expr=filter_expr,
                    filter_params=filter_params,
                )
            sparse_search = AnnSearchRequest(
                data=[query_text],
                anns_field="sparse_embedding",
                param={"metric_type": "BM25", "params": {"drop_ratio_search": 0.2}},
                limit=max(top_k * 2, 20),
                expr=filter_expr,
                **req_kwargs,
            )
        else:
            sparse_search = AnnSearchRequest(
                data=[sparse_embedding or {}],
                anns_field="sparse_embedding",
                param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
                limit=max(top_k * 2, 20),
                expr=filter_expr,
                **req_kwargs,
            )

        reranker = RRFRanker(k=rrf_k)

        results = self._run_with_reconnect(
            lambda client: client.hybrid_search(
                collection_name=self.collection_name,
                reqs=[dense_search, sparse_search],
                ranker=reranker,
                limit=top_k,
                output_fields=output_fields,
            )
        )

        formatted_results = []
        for hits in results:
            for hit in hits:
                formatted_results.append(self._extract_hit_fields(hit))
        return formatted_results

    def dense_retrieve(
        self,
        dense_embedding: list[float],
        top_k: int = 5,
        filter_expr: str = "",
        filter_params: dict | None = None,
    ) -> list[dict]:
        """仅使用密集向量检索（或用于降级与消融对比）。"""
        output_fields = self._active_output_fields()
        kwargs = {"filter_params": filter_params} if filter_params else {}
        results = self._run_with_reconnect(
            lambda client: client.search(
                collection_name=self.collection_name,
                data=[dense_embedding],
                anns_field="dense_embedding",
                search_params={"metric_type": "IP", "params": {"ef": 64}},
                limit=top_k,
                output_fields=output_fields,
                filter=filter_expr,
                **kwargs,
            )
        )

        formatted_results = []
        for hits in results:
            for hit in hits:
                formatted_results.append(self._extract_hit_fields(hit))
        return formatted_results

    def delete(self, filter_expr: str, filter_params: dict | None = None):
        """删除数据，支持参数化 filter_params 防止表达式注入。"""
        kwargs = {"filter_params": filter_params} if filter_params else {}
        return self._run_with_reconnect(
            lambda client: client.delete(
                collection_name=self.collection_name,
                filter=filter_expr,
                **kwargs,
            )
        )

    def delete_by_filename(self, filename: str, kb_id: Optional[str] = None):
        """使用参数化过滤表达式按文件名（及可选 kb_id）安全删除分块。"""
        if kb_id:
            kb_expr, kb_params = self.build_kb_filter(kb_id)
            return self.delete(
                filter_expr=f"filename == {{filename}} and {kb_expr}",
                filter_params={"filename": filename, **kb_params},
            )
        return self.delete(
            filter_expr="filename == {filename}",
            filter_params={"filename": filename},
        )

    def delete_by_kb(self, kb_id: str):
        """按知识库 ID 参数化删除该知识库下全部向量分块。"""
        kb_expr, kb_params = self.build_kb_filter(kb_id)
        return self.delete(filter_expr=kb_expr, filter_params=kb_params)

    def has_collection(self) -> bool:
        """检查集合是否存在"""
        return self._run_with_reconnect(lambda client: client.has_collection(self.collection_name))

    def drop_collection(self):
        """删除集合（用于重建 schema）"""

        def _drop(client: MilvusClient):
            if client.has_collection(self.collection_name):
                client.drop_collection(self.collection_name)
            self._native_bm25_cached = None

        self._run_with_reconnect(_drop)
