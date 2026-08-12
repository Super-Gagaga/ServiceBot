"""向量检索器测试 —— FakeEmbeddings 注入真实 ChromaDB 路径，全程离线。

FakeEmbeddings 用「字符 bigram → 哈希桶」构造确定性向量：
无重叠的文本向量近似正交，有共享 bigram 的文本余弦相似度更高，
足以验证检索契约 / 幂等入库 / 语料变更重嵌入等工程行为（语义质量由真机验证）。
"""
from __future__ import annotations

import zlib

import pytest

from servicebot.knowledge.corpus import KNOWLEDGE_BASE
from servicebot.knowledge.vector_store import ChromaRetriever, vector_db_exists

_PUNCT = set("，。、！？?!,.;:：；()（）[]【】「」\"' \t\n\r")


class FakeEmbeddings:
    """确定性假嵌入：字符 bigram 计数 → 固定维归一化向量。

    用 crc32 而非内置 hash() 做桶映射 —— 后者对字符串按进程随机加盐，
    不同进程的撞桶模式不同会导致测试随机挂；crc32 跨进程稳定。
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.doc_calls = 0  # embed_documents 调用次数（验证幂等）

    def _vec(self, text: str) -> list[float]:
        chars = [c for c in text if c.strip() and c not in _PUNCT]
        vec = [0.0] * self.dim
        for i in range(len(chars) - 1):
            vec[zlib.crc32((chars[i] + chars[i + 1]).encode("utf-8")) % self.dim] += 1.0
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec] if norm else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture()
def retriever(tmp_path):
    emb = FakeEmbeddings()
    r = ChromaRetriever(KNOWLEDGE_BASE, emb, path=str(tmp_path / "vecdb"))
    r.ensure_indexed()
    return r, emb


def test_relevance_top1_invoice(retriever):
    """发票查询 top-1 应命中发票条目（FakeEmbeddings 下词面重叠即语义）。"""
    r, _ = retriever
    hits = r.retrieve("发票怎么开具，需要多久", k=2)
    assert hits, "应至少返回一条"
    assert hits[0]["id"] == "kb_invoice"


def test_hit_contract(retriever):
    """命中条目必须含 id/title/content/score，score 在 (0, 1]。"""
    r, _ = retriever
    hits = r.retrieve("退款多久到账", k=3)
    assert 1 <= len(hits) <= 3
    for h in hits:
        assert {"id", "title", "content", "score"} <= set(h)
        assert 0 < h["score"] <= 1


def test_k_limits_results(retriever):
    r, _ = retriever
    assert len(r.retrieve("物流查询", k=2)) == 2


def test_blank_query_returns_empty(retriever):
    r, _ = retriever
    assert r.retrieve("   ") == []


def test_ensure_indexed_idempotent(retriever):
    """语料未变时重复 ensure_indexed 不再调嵌入 API。"""
    r, emb = retriever
    assert emb.doc_calls == 1  # 首次入库已嵌入一次
    assert r.ensure_indexed() is False  # 第二次：跳过
    assert emb.doc_calls == 1  # 没有重新嵌入


def test_corpus_change_triggers_reindex(tmp_path):
    """语料变更后 ensure_indexed 重嵌入，且能检索到新增条目。"""
    emb = FakeEmbeddings()
    docs = [dict(d) for d in KNOWLEDGE_BASE]
    r = ChromaRetriever(docs, emb, path=str(tmp_path / "vecdb"))
    r.ensure_indexed()

    new_doc = {
        "id": "kb_test_new",
        "title": "夜间配送",
        "content": "支持夜间配送的城市可在下单时选择晚间时段送达。",
    }
    docs.append(new_doc)
    assert r.ensure_indexed() is True
    assert emb.doc_calls == 2  # 重嵌入了一次

    # 查询刻意与新增条目共享词面（夜间/配送/时段）——FakeEmbeddings 是词面语义
    hits = r.retrieve("支持夜间配送的时段怎么选", k=2)
    assert "kb_test_new" in [h["id"] for h in hits]


def test_model_change_triggers_reindex(tmp_path):
    """嵌入模型指纹变化 → hash 变化 → 旧向量作废重嵌入。"""
    emb = FakeEmbeddings()
    r = ChromaRetriever(KNOWLEDGE_BASE, emb, path=str(tmp_path / "vecdb"),
                        model_tag="test:model-a")
    r.ensure_indexed()
    assert emb.doc_calls == 1

    # 同语料、同库，但换了模型：必须重嵌入
    r2 = ChromaRetriever(KNOWLEDGE_BASE, emb, path=str(tmp_path / "vecdb"),
                         model_tag="test:model-b")
    assert r2.ensure_indexed() is True
    assert emb.doc_calls == 2


def test_vector_db_exists(monkeypatch, tmp_path):
    """auto 模式的启用探测：目录存在才判真。"""
    from servicebot.config import settings

    monkeypatch.setattr(settings, "vector_db_path", str(tmp_path / "none"))
    assert vector_db_exists() is False
    (tmp_path / "none").mkdir()
    assert vector_db_exists() is True


def test_dispatcher_auto_falls_back_without_db(monkeypatch, tmp_path):
    """auto 模式：向量库目录不存在 → 直接走 TF-IDF，不碰 chromadb。"""
    import servicebot.knowledge.retriever as R

    monkeypatch.setattr(R.settings, "rag_provider", "auto")
    monkeypatch.setattr(R.settings, "vector_db_path", str(tmp_path / "nonexistent"))
    R._retriever = None
    R._fallback = None
    try:
        hits = R.retrieve("发票怎么开具，需要多久", k=2)
        assert hits and hits[0]["id"] == "kb_invoice"
        assert "TF-IDF" in R.retriever_info()
    finally:
        R._retriever = None  # 还原单例，避免影响其他测试
        R._fallback = None
