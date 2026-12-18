"""Milvus 客户端 - 支持密集向量+稀疏向量混合检索与参数化安全过滤"""

import os
import threading
from dotenv import load_dotenv
from pymilvus import AnnSearchRequest, DataType, MilvusClient, RRFRanker

load_dotenv()

# Milvus 单次 query 的 limit 上限（超出会报 invalid max query result window）
QUERY_MAX_LIMIT = 16384


class MilvusManager:
    """Milvus 连接和集合管理 - 支持混合检索与参数化过滤表达式"""

    def __init__(self):
        self.host = os.getenv("MILVUS_HOST", "localhost")
        self.port = os.getenv("MILVUS_PORT", "19530")
        self.collection_name = os.getenv("MILVUS_COLLECTION", "embeddings_collection")
        self.uri = f"http://{self.host}:{self.port}"
        self.client = None
        self._client_lock = threading.Lock()

    def _get_client(self) -> MilvusClient:
        # Lazy-create client to avoid blocking app import/startup when Milvus is temporarily unavailable.
        if self.client is None:
            self.client = MilvusClient(uri=self.uri)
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
            self.client = MilvusClient(uri=self.uri)
            return self.client

    def _run_with_reconnect(self, action):
        try:
            return action(self._get_client())
        except Exception as exc:
            if not self._should_reconnect(exc):
                raise
            client = self._reconnect_client()
            return action(client)

    def init_collection(self, dense_dim: int | None = None):
        """
        初始化 Milvus 集合 - 同时支持密集向量和稀疏向量
        :param dense_dim: 密集向量维度；默认读环境变量 DENSE_EMBEDDING_DIM（本地 BAAI/bge-m3 为 1024）
        """
        if dense_dim is None:
            dense_dim = int(os.getenv("DENSE_EMBEDDING_DIM", "1024"))

        def _init(client: MilvusClient):
            if not client.has_collection(self.collection_name):
                schema = client.create_schema(auto_id=True, enable_dynamic_field=True)

                # 主键
                schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)

                # 密集向量（来自 embedding 模型）
                schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=dense_dim)

                # 稀疏向量（来自 BM25）
                schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)

                # 文本和元数据字段
                schema.add_field("text", DataType.VARCHAR, max_length=2000)
                schema.add_field("filename", DataType.VARCHAR, max_length=255)
                schema.add_field("file_type", DataType.VARCHAR, max_length=50)
                schema.add_field("file_path", DataType.VARCHAR, max_length=1024)
                schema.add_field("page_number", DataType.INT64)
                schema.add_field("chunk_idx", DataType.INT64)

                # Auto-merging 所需层级字段
                schema.add_field("chunk_id", DataType.VARCHAR, max_length=512)
                schema.add_field("parent_chunk_id", DataType.VARCHAR, max_length=512)
                schema.add_field("root_chunk_id", DataType.VARCHAR, max_length=512)
                schema.add_field("chunk_level", DataType.INT64)

                # 为两种向量分别创建索引
                index_params = client.prepare_index_params()

                # 密集向量索引 - 使用 HNSW（更适合混合检索）
                index_params.add_index(
                    field_name="dense_embedding",
                    index_type="HNSW",
                    metric_type="IP",
                    params={"M": 16, "efConstruction": 256},
                )

                # 稀疏向量索引
                index_params.add_index(
                    field_name="sparse_embedding",
                    index_type="SPARSE_INVERTED_INDEX",
                    metric_type="IP",
                    params={"drop_ratio_build": 0.2},
                )

                client.create_collection(
                    collection_name=self.collection_name,
                    schema=schema,
                    index_params=index_params,
                )

        self._run_with_reconnect(_init)

    def insert(self, data: list[dict]):
        """插入数据到 Milvus"""
        return self._run_with_reconnect(lambda client: client.insert(self.collection_name, data))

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
    ) -> list:
        """使用参数化过滤表达式按文件名安全查询分块。"""
        return self.query_all(
            filter_expr="filename == {filename}",
            filter_params={"filename": filename},
            output_fields=output_fields,
        )

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict]:
        """根据 chunk_id 批量参数化查询分块（用于 Auto-merging 拉取父块）。"""
        ids = [item for item in chunk_ids if item]
        if not ids:
            return []
        return self.query(
            filter_expr="chunk_id in {chunk_ids}",
            filter_params={"chunk_ids": ids},
            output_fields=[
                "text",
                "filename",
                "file_type",
                "page_number",
                "chunk_id",
                "parent_chunk_id",
                "root_chunk_id",
                "chunk_level",
                "chunk_idx",
            ],
            limit=len(ids),
        )

    def hybrid_retrieve(
        self,
        dense_embedding: list[float],
        sparse_embedding: dict,
        top_k: int = 5,
        rrf_k: int = 60,
        filter_expr: str = "",
        filter_params: dict | None = None,
    ) -> list[dict]:
        """
        混合检索 - 使用 RRF 融合密集向量和稀疏向量的检索结果
        """
        output_fields = [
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

        req_kwargs = {"expr_params": filter_params} if filter_params else {}

        dense_search = AnnSearchRequest(
            data=[dense_embedding],
            anns_field="dense_embedding",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=top_k * 2,
            expr=filter_expr,
            **req_kwargs,
        )

        sparse_search = AnnSearchRequest(
            data=[sparse_embedding],
            anns_field="sparse_embedding",
            param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
            limit=top_k * 2,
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
                formatted_results.append(
                    {
                        "id": hit.get("id"),
                        "text": hit.get("text", ""),
                        "filename": hit.get("filename", ""),
                        "file_type": hit.get("file_type", ""),
                        "page_number": hit.get("page_number", 0),
                        "chunk_id": hit.get("chunk_id", ""),
                        "parent_chunk_id": hit.get("parent_chunk_id", ""),
                        "root_chunk_id": hit.get("root_chunk_id", ""),
                        "chunk_level": hit.get("chunk_level", 0),
                        "chunk_idx": hit.get("chunk_idx", 0),
                        "score": hit.get("distance", 0.0),
                    }
                )

        return formatted_results

    def dense_retrieve(
        self,
        dense_embedding: list[float],
        top_k: int = 5,
        filter_expr: str = "",
        filter_params: dict | None = None,
    ) -> list[dict]:
        """仅使用密集向量检索（降级模式，用于稀疏向量不可用时）。"""
        kwargs = {"filter_params": filter_params} if filter_params else {}
        results = self._run_with_reconnect(
            lambda client: client.search(
                collection_name=self.collection_name,
                data=[dense_embedding],
                anns_field="dense_embedding",
                search_params={"metric_type": "IP", "params": {"ef": 64}},
                limit=top_k,
                output_fields=[
                    "text",
                    "filename",
                    "file_type",
                    "page_number",
                    "chunk_id",
                    "parent_chunk_id",
                    "root_chunk_id",
                    "chunk_level",
                    "chunk_idx",
                ],
                filter=filter_expr,
                **kwargs,
            )
        )

        formatted_results = []
        for hits in results:
            for hit in hits:
                entity = hit.get("entity", {})
                formatted_results.append(
                    {
                        "id": hit.get("id"),
                        "text": entity.get("text", ""),
                        "filename": entity.get("filename", ""),
                        "file_type": entity.get("file_type", ""),
                        "page_number": entity.get("page_number", 0),
                        "chunk_id": entity.get("chunk_id", ""),
                        "parent_chunk_id": entity.get("parent_chunk_id", ""),
                        "root_chunk_id": entity.get("root_chunk_id", ""),
                        "chunk_level": entity.get("chunk_level", 0),
                        "chunk_idx": entity.get("chunk_idx", 0),
                        "score": hit.get("distance", 0.0),
                    }
                )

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

    def delete_by_filename(self, filename: str):
        """使用参数化过滤表达式按文件名安全删除分块。"""
        return self.delete(
            filter_expr="filename == {filename}",
            filter_params={"filename": filename},
        )

    def has_collection(self) -> bool:
        """检查集合是否存在"""
        return self._run_with_reconnect(lambda client: client.has_collection(self.collection_name))

    def drop_collection(self):
        """删除集合（用于重建 schema）"""

        def _drop(client: MilvusClient):
            if client.has_collection(self.collection_name):
                client.drop_collection(self.collection_name)

        self._run_with_reconnect(_drop)
