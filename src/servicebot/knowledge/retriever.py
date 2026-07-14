"""知识库检索器 —— 按 RAG_PROVIDER 分发：向量检索（ChromaDB）或 TF-IDF。

两种实现共用同一契约 retrieve(query, k) -> list[dict(id, title, content, score)]，
上层（agent/nodes.py 的 RAG 节点）完全无感知，可一键切换。

- vector : 语义嵌入 + ChromaDB 持久化（见 vector_store.py，嵌入见 llm/embeddings.py）。
           需先 python scripts/build_kb.py 入库；失败直接报错，不静默降级。
- tfidf  : jieba 分词 + TF-IDF + 余弦相似度（零网络、零下载的离线方案，
           最初版实现，现保留为兜底与测试默认值）。
- auto   : 向量库目录存在则用向量检索；构建或查询失败自动告警并降级 TF-IDF，
           保证任何环境下 RAG 都可用（默认值）。

auto 的降级是"会话级"的：一旦向量检索在运行期失败，后续查询都走 TF-IDF，
避免每条消息都重试一次注定失败的网络调用。
"""
from __future__ import annotations

import logging
import math
import warnings
from collections import Counter

import numpy as np

from servicebot.config import settings
from servicebot.knowledge.corpus import KNOWLEDGE_BASE
from servicebot.observability import get_logger, log_event

# 混合分词：jieba 词语 ∪ 字符二元组（char-bigram）。
# 单用 jieba 会出现"开发票"被切成"开发/票"而漏匹配"发票开具"的问题；
# 叠加字符 bigram 后，"发票"作为 bigram 仍可命中，召回更稳。
_PUNCT = set("，。、！？?!,.;:：；()（）[]【】「」\"' \t\n\r")

_log = get_logger("knowledge")

try:
    import jieba

    _HAS_JIEBA = True
except Exception:  # pragma: no cover
    _HAS_JIEBA = False


def _char_bigrams(text: str) -> list[str]:
    chars = [c for c in text if c.strip() and c not in _PUNCT]
    return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    if _HAS_JIEBA:
        tokens += [t for t in jieba.cut(text) if t.strip() and t not in _PUNCT and len(t) > 1]
    tokens += _char_bigrams(text)
    return tokens


def _tokenizer_name() -> str:
    return "jieba+char-bigram" if _HAS_JIEBA else "char-bigram"


class TfidfRetriever:
    """基于 TF-IDF + 余弦相似度的中文检索器。"""

    def __init__(self, docs: list[dict]):
        self.docs = docs
        # 文档词项集合
        self.doc_tokens: list[list[str]] = [_tokenize(d["title"] + " " + d["content"]) for d in docs]
        # 语料词频文档数（DF）
        df = Counter()
        for toks in self.doc_tokens:
            for t in set(toks):
                df[t] += 1
        n = len(docs)
        # IDF：加 1 平滑
        self.idf = {t: math.log((n + 1) / (cnt + 1)) + 1.0 for t, cnt in df.items()}
        self.vocab = list(self.idf.keys())
        self._vocab_idx = {t: i for i, t in enumerate(self.vocab)}
        # 预计算每个文档的 TF-IDF 向量并归一化
        self.doc_vectors = np.array(
            [self._tfidf_vector(toks) for toks in self.doc_tokens], dtype=float
        )
        norms = np.linalg.norm(self.doc_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.doc_vectors /= norms

    def _tfidf_vector(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=float)
        tf = Counter(tokens)
        for t, cnt in tf.items():
            idx = self._vocab_idx.get(t)
            if idx is not None:
                vec[idx] = cnt * self.idf[t]
        return vec

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """返回与 query 最相关的 k 条文档（含相似度 score）。"""
        qv = self._tfidf_vector(_tokenize(query))
        nq = np.linalg.norm(qv)
        if nq == 0:
            return []
        qv = qv / nq
        scores = self.doc_vectors @ qv  # 余弦相似度（文档已归一化）
        top = np.argsort(-scores)[:k]
        results = []
        for i in top:
            if scores[i] <= 0:
                continue
            r = dict(self.docs[i])
            r["score"] = round(float(scores[i]), 4)
            results.append(r)
        return results


# --------------------------------------------------------------------------- #
# 检索器调度（懒加载单例：首次检索时构建，auto 模式运行期可降级）
# --------------------------------------------------------------------------- #
_retriever = None  # 主检索器（向量或 TF-IDF）
_fallback = None   # auto 降级后的 TF-IDF 检索器（会话级，只建一次）


def _build_vector_retriever():
    """构建向量检索器：嵌入实例 + ChromaDB + 幂等入库检查。"""
    # 延迟导入：纯 TF-IDF 环境（未装 chromadb / 测试）不加载这些模块
    from servicebot.knowledge import vector_store
    from servicebot.llm import embeddings as emb

    r = vector_store.ChromaRetriever(
        KNOWLEDGE_BASE, emb.get_embeddings(), model_tag=emb.model_tag()
    )
    r.ensure_indexed()  # 语料或嵌入模型有变才重嵌入（幂等）
    return r


def _build_retriever():
    """按 settings.rag_provider 构建检索器。"""
    provider = settings.rag_provider
    if provider == "tfidf":
        return TfidfRetriever(KNOWLEDGE_BASE)
    if provider == "vector":
        return _build_vector_retriever()
    if provider == "auto":
        # 延迟导入：仅探测目录，不加载 chromadb
        from servicebot.knowledge.vector_store import vector_db_exists

        if vector_db_exists():
            try:
                return _build_vector_retriever()
            except Exception as exc:  # 嵌入未配置/网络失败/库损坏等
                warnings.warn(
                    f"向量检索初始化失败，本次会话降级 TF-IDF：{exc}", stacklevel=2
                )
                log_event(_log, "rag_fallback", level=logging.WARNING,
                          stage="init", error=str(exc))
                return TfidfRetriever(KNOWLEDGE_BASE)
        return TfidfRetriever(KNOWLEDGE_BASE)
    raise ValueError(f"未知的 RAG_PROVIDER: {provider}（仅支持 auto / vector / tfidf）")


def _current():
    global _retriever
    if _retriever is None:
        _retriever = _build_retriever()
    return _retriever


def retrieve(query: str, k: int = 3) -> list[dict]:
    """便捷入口：检索知识库（检索器类型由 RAG_PROVIDER 决定）。"""
    global _retriever, _fallback
    r = _current()
    try:
        return r.retrieve(query, k)
    except Exception as exc:
        if settings.rag_provider != "auto":
            raise  # 显式 vector/tfidf 模式：错误直接暴露，便于排查
        # auto：查询期失败（如嵌入 API 不可达）→ 会话级降级 TF-IDF
        if _fallback is None:
            _fallback = TfidfRetriever(KNOWLEDGE_BASE)
        warnings.warn(f"向量检索查询失败，本次会话降级 TF-IDF：{exc}", stacklevel=2)
        log_event(_log, "rag_fallback", level=logging.WARNING,
                  stage="query", error=str(exc))
        _retriever = _fallback
        return _fallback.retrieve(query, k)


def retriever_info() -> str:
    """当前生效的检索器描述（UI 展示 / 调试用）。"""
    from servicebot.knowledge import vector_store
    from servicebot.llm.embeddings import embedding_provider

    r = _current()
    if isinstance(r, vector_store.ChromaRetriever):
        return f"向量检索（ChromaDB + {embedding_provider()} 嵌入）"
    return f"TF-IDF（{_tokenizer_name()}）"


def __getattr__(name: str):
    """模块级 `retriever` 属性按需构建（保持旧用法 retriever.retrieve 可用）。"""
    if name == "retriever":
        return _current()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def tokenizer_name() -> str:
    """返回当前分词器名（用于展示 / 调试）。"""
    return _tokenizer_name()
