"""文本向量化服务 - 本地懒加载 BGE-M3 稠密向量 + 改进版应用层 BM25 稀疏向量兼容层"""

from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import threading

from dotenv import load_dotenv

load_dotenv()

_DEFAULT_STATE_PATH = Path(__file__).resolve().parent.parent / "data" / "bm25_state.json"

# Match CJK characters OR alphanumeric/version tokens (preserving numbers like 2026, 404, bge-m3).
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+(?:[-_.][a-z0-9]+)*", re.IGNORECASE)


def _create_dense_embedder():
    from langchain_huggingface import HuggingFaceEmbeddings

    model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    device = os.getenv("EMBEDDING_DEVICE", "cpu")
    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={
                "device": device,
                "local_files_only": True,
                "model_kwargs": {"use_safetensors": False},
            },
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception:
        try:
            return HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": device, "local_files_only": True},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception:
            return HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True},
            )


class EmbeddingService:
    """文本向量化服务：线程安全懒加载本地 BGE-M3 + 向后兼容的应用层 BM25（Milvus 2.5 原生 BM25 为首选）。"""

    def __init__(self, state_path: Path | str | None = None, *, eager_load: bool = False):
        self._embedder = None
        self._embedder_lock = threading.Lock()
        self._state_path = Path(state_path or os.getenv("BM25_STATE_PATH", _DEFAULT_STATE_PATH))
        self._lock = threading.Lock()

        # BM25 参数（仅用于旧集合降级兼容）
        self.k1 = 1.5
        self.b = 0.75

        self._vocab: dict[str, int] = {}
        self._vocab_counter = 0
        self._doc_freq: Counter[str] = Counter()
        self._total_docs = 0
        self._sum_token_len = 0
        self._avg_doc_len = 1.0

        self._load_state()
        if eager_load:
            self._get_embedder()

    def _get_embedder(self):
        if self._embedder is None:
            with self._embedder_lock:
                if self._embedder is None:
                    self._embedder = _create_dense_embedder()
        return self._embedder

    def _recompute_avg_len(self) -> None:
        self._avg_doc_len = (
            self._sum_token_len / self._total_docs if self._total_docs > 0 else 1.0
        )

    def _load_state(self) -> None:
        path = self._state_path
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if raw.get("version") != 1:
            return
        self._vocab = {str(k): int(v) for k, v in raw.get("vocab", {}).items()}
        self._doc_freq = Counter({str(k): int(v) for k, v in raw.get("doc_freq", {}).items()})
        self._total_docs = int(raw.get("total_docs", 0))
        self._sum_token_len = int(raw.get("sum_token_len", 0))
        if self._vocab:
            self._vocab_counter = max(self._vocab.values()) + 1
        else:
            self._vocab_counter = 0
        self._recompute_avg_len()

    def _persist_unlocked(self) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "total_docs": self._total_docs,
            "sum_token_len": self._sum_token_len,
            "vocab": self._vocab,
            "doc_freq": dict(self._doc_freq),
        }
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._state_path)

    def _persist(self) -> None:
        with self._lock:
            self._persist_unlocked()

    def increment_add_documents(self, texts: list[str]) -> None:
        """增量更新本地 BM25 语料统计（仅在未启用 Milvus 原生 BM25 时调用）。"""
        if not texts:
            return
        with self._lock:
            for text in texts:
                tokens = self.tokenize(text)
                doc_len = len(tokens)
                self._sum_token_len += doc_len
                self._total_docs += 1
                for token in set(tokens):
                    if token not in self._vocab:
                        self._vocab[token] = self._vocab_counter
                        self._vocab_counter += 1
                    self._doc_freq[token] += 1
            self._recompute_avg_len()
            self._persist_unlocked()

    def increment_remove_documents(self, texts: list[str]) -> None:
        """从本地 BM25 语料统计中移除文档集合（仅在未启用 Milvus 原生 BM25 时调用）。"""
        if not texts:
            return
        with self._lock:
            for text in texts:
                tokens = self.tokenize(text)
                doc_len = len(tokens)
                self._sum_token_len = max(0, self._sum_token_len - doc_len)
                self._total_docs = max(0, self._total_docs - 1)
                for token in set(tokens):
                    if token not in self._doc_freq:
                        continue
                    self._doc_freq[token] -= 1
                    if self._doc_freq[token] <= 0:
                        del self._doc_freq[token]
            self._recompute_avg_len()
            self._persist_unlocked()

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            return self._get_embedder().embed_documents(texts)
        except Exception as exc:
            raise Exception(f"本地嵌入模型调用失败: {exc}") from exc

    def tokenize(self, text: str) -> list[str]:
        """切分中英文与数字/型号词元（保留 2026、404、bge-m3 等关键标识符）。"""
        if not text:
            return []
        lowered = text.lower()
        tokens: list[str] = []
        for match in _TOKEN_RE.finditer(lowered):
            tok = match.group(0)
            tokens.append(tok)
            # Also split hyphenated/dotted compound identifiers (e.g. bge-m3 -> bge, m3) for high recall.
            if any(sep in tok for sep in ("-", "_", ".")):
                for part in re.split(r"[-_.]+", tok):
                    if part and part != tok:
                        tokens.append(part)
        return tokens

    def _sparse_vector_for_text_unlocked(self, text: str) -> tuple[dict, bool]:
        tokens = self.tokenize(text)
        doc_len = len(tokens)
        tf = Counter(tokens)
        sparse_vector: dict[int, float] = {}
        vocab_changed = False
        n = max(self._total_docs, 0)
        avg = max(self._avg_doc_len, 1.0)

        for token, freq in tf.items():
            if token not in self._vocab:
                self._vocab[token] = self._vocab_counter
                self._vocab_counter += 1
                vocab_changed = True

            idx = self._vocab[token]
            df = self._doc_freq.get(token, 0)
            if df == 0:
                idf = math.log((n + 1) / 1)
            else:
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)

            numerator = freq * (self.k1 + 1)
            denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / avg)
            score = idf * numerator / denominator
            if score > 0:
                sparse_vector[idx] = float(score)

        return sparse_vector, vocab_changed

    def get_sparse_embedding(self, text: str) -> dict:
        with self._lock:
            sparse_vector, vocab_changed = self._sparse_vector_for_text_unlocked(text)
            if vocab_changed:
                self._persist_unlocked()
        return sparse_vector

    def get_sparse_embeddings(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        with self._lock:
            out: list[dict] = []
            any_new_vocab = False
            for text in texts:
                sparse_vector, vocab_changed = self._sparse_vector_for_text_unlocked(text)
                out.append(sparse_vector)
                any_new_vocab = any_new_vocab or vocab_changed
            if any_new_vocab:
                self._persist_unlocked()
        return out

    def get_all_embeddings(self, texts: list[str]) -> tuple[list[list[float]], list[dict]]:
        dense_embeddings = self.get_embeddings(texts)
        sparse_embeddings = self.get_sparse_embeddings(texts)
        return dense_embeddings, sparse_embeddings


# 全进程唯一实例（按需懒加载 BGE-M3，大幅降低导入与测试启动开销）
embedding_service = EmbeddingService()
