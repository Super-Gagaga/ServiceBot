"""知识库向量入库 —— 嵌入语料并写入 ChromaDB（幂等，语料未变则跳过）。

用法（仓库根目录）： python scripts/build_kb.py

做什么：
1. 按配置构建嵌入模型（智谱 embedding-3 或本地 Ollama nomic-embed-text）；
2. 嵌入 knowledge/corpus.py 的全部条目，upsert 进 var/vector_db/；
3. 语料内容 hash 存入 collection metadata —— 重复执行不重复嵌入（省 API 费用）；
4. 跑冒烟查询验证检索质量。

跑完后 RAG_PROVIDER=auto（默认）即自动切换到向量检索。
"""
from __future__ import annotations

from servicebot.config import settings
from servicebot.knowledge import vector_store
from servicebot.knowledge.corpus import KNOWLEDGE_BASE
from servicebot.llm.embeddings import embedding_provider, get_embeddings, model_tag


def main() -> None:
    print(f"嵌入提供方：{embedding_provider()}（{model_tag()}）")
    print(f"向量库路径：{settings.vector_db_path}")
    print(f"语料条目数：{len(KNOWLEDGE_BASE)}")

    retriever = vector_store.ChromaRetriever(
        KNOWLEDGE_BASE, get_embeddings(), model_tag=model_tag()
    )
    embedded = retriever.ensure_indexed()
    if embedded:
        print("✅ 已嵌入并入库完成")
    else:
        print("✅ 语料与嵌入模型均未变化，跳过重嵌入（已有索引可用）")

    # 冒烟查询：验证 top-1 命中发票条目
    hits = retriever.retrieve("发票怎么开具，需要多久", k=2)
    print(f"冒烟查询「发票怎么开具，需要多久」→ " + "、".join(
        f"{h['id']}({h['score']:.2f})" for h in hits
    ))
    if hits and hits[0]["id"] == "kb_invoice":
        print("✅ 冒烟通过：top-1 命中 kb_invoice")
    else:
        print("⚠️ 冒烟未命中预期条目，请检查嵌入模型质量")


if __name__ == "__main__":
    main()
