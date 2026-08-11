"""向量检索器 —— ChromaDB 持久化 + 语义嵌入。

与 retriever.py 的 TfidfRetriever 实现同一契约：
  retrieve(query, k) -> list[dict(id, title, content, score)]
上层（agent/nodes.py 的 RAG 节点）对两种检索器无感知。

设计要点：
- ChromaDB 全部懒导入：未装 chromadb 的环境（纯 TF-IDF 用户/CI）不受影响；
- 余弦相似度建库（hnsw:space=cosine），score = 1 - distance，clamp 到 (0, 1]，
  与 TF-IDF 的余弦分数量纲一致；
- ensure_indexed() 幂等入库：把语料内容 hash 存进 collection metadata，
  语料未变则跳过重嵌入 —— 每次启动不再重复调嵌入 API（省费用、也省时间）；
- 嵌入文本 = title + content（标题携带最强语义信号，与 TF-IDF 分词口径一致）。
"""
from __future__ import annotations

import hashlib
import os

from servicebot.config import settings

# collection 名（单语料场景固定即可）
_COLLECTION = "servicebot_kb"


class ChromaRetriever:
    """基于 ChromaDB + 嵌入模型的语义检索器。

    embeddings 需实现 embed_documents(list[str]) / embed_query(str)
    （langchain 的 Embeddings 协议），测试时可注入 FakeEmbeddings。
    """

    def __init__(self, docs: list[dict], embeddings, path: str | None = None,
                 model_tag: str = ""):
        """
        Args:
            docs: 语料条目（id/title/content）。
            embeddings: Embeddings 协议实例（embed_documents / embed_query）。
            path: ChromaDB 持久化目录，默认读配置。
            model_tag: 嵌入模型指纹（llm/embeddings.model_tag）。参与语料 hash ——
                换嵌入模型后 hash 变化，旧向量自动作废重嵌入。
        """
        self.docs = docs
        self.embeddings = embeddings
        self.model_tag = model_tag
        self.path = path or settings.vector_db_path

        # 延迟导入：chromadb 较重且非必需依赖
        import chromadb

        # 匿名遥测关闭（不向外发送任何数据）
        self._client = chromadb.PersistentClient(
            path=self.path,
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        self._col = self._client.get_or_create_collection(
            name=_COLLECTION,
            metadata={"hnsw:space": "cosine"},  # 余弦距离（相似度 = 1 - distance）
        )

    # ------------------------------------------------------------------ #
    # 入库（幂等）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _corpus_hash(docs: list[dict], model_tag: str = "") -> str:
        """语料+模型指纹的 hash：条目增删改或换嵌入模型都会改变它。"""
        h = hashlib.sha256()
        h.update(model_tag.encode("utf-8"))
        for d in sorted(docs, key=lambda x: x["id"]):
            h.update(d["id"].encode("utf-8"))
            h.update(d["title"].encode("utf-8"))
            h.update(d["content"].encode("utf-8"))
        return h.hexdigest()

    def ensure_indexed(self) -> bool:
        """确保语料已入库；hash 未变则跳过（返回 False 表示未重嵌入）。

        Returns:
            True  = 本次执行了嵌入入库；
            False = 语料与嵌入模型均未变化，跳过（已有索引可用）。
        """
        docs_hash = self._corpus_hash(self.docs, self.model_tag)
        if self._col.metadata and self._col.metadata.get("corpus_hash") == docs_hash:
            return False

        texts = [f"{d['title']}\n{d['content']}" for d in self.docs]
        vectors = self.embeddings.embed_documents(texts)
        self._col.upsert(
            ids=[d["id"] for d in self.docs],
            embeddings=vectors,
            documents=[d["content"] for d in self.docs],
            metadatas=[{"title": d["title"]} for d in self.docs],  # 标量元数据
        )
        # 把语料 hash 写回 collection metadata，供下次启动比对。
        # 注意 modify 不能携带 hnsw:space（chroma 视为修改距离函数会报错）；
        # 距离函数在建库时已固化到 HNSW 段，metadata 被替换不影响余弦检索。
        self._col.modify(metadata={"corpus_hash": docs_hash})
        return True

    # ------------------------------------------------------------------ #
    # 检索（契约与 TfidfRetriever 一致）
    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """返回与 query 语义最相关的 k 条文档（含相似度 score）。"""
        if not query.strip():
            return []
        qv = self.embeddings.embed_query(query)
        res = self._col.query(query_embeddings=[qv], n_results=min(k, len(self.docs)))

        results: list[dict] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0] if res.get("distances") else [1.0] * len(ids)
        for i, doc_id in enumerate(ids):
            # 余弦距离 → 相似度；数值噪声可能产生微小负值/超 1，统一 clamp 到 (0, 1]
            score = min(max(1.0 - float(dists[i]), 1e-4), 1.0)
            results.append({
                "id": doc_id,
                "title": (metas[i] or {}).get("title", ""),
                "content": docs[i] or "",
                "score": round(score, 4),
            })
        return results


def vector_db_exists() -> bool:
    """向量库目录是否已建（auto 模式据此判断是否启用语义检索）。

    目录存在但为空/损坏时由上层构建逻辑兜底，这里只做廉价的文件系统探测。
    """
    return os.path.isdir(settings.vector_db_path)
