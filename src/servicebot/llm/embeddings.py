"""嵌入模型抽象层 —— 按配置返回可用的 Embeddings（供 RAG 向量检索使用）。

与 factory.py 的 LLM 抽象同构：
- openai : OpenAI 兼容接口（智谱 embedding-3 等），用 langchain_openai.OpenAIEmbeddings
- ollama : 本地 Ollama，用 langchain_ollama.OllamaEmbeddings

注意 DeepSeek 不提供嵌入 API —— 若 LLM_PROVIDER 指向 DeepSeek 而 EMBEDDING_PROVIDER
未显式配置，实例能构建但调用时会报错；auto 检索模式下该错误会被捕获并降级 TF-IDF。

嵌入实例由调用方按需构建（knowledge/retriever.py 建检索器时、scripts/build_kb.py
入库时），属低频操作，无需像 LLM 那样维护会话级单例。
"""
from __future__ import annotations

from servicebot.config import settings


def _build_openai():
    """构建 OpenAI 兼容嵌入模型（智谱 / OpenAI 等）。"""
    # 延迟导入：未装 langchain-openai 的环境不受影响
    from langchain_openai import OpenAIEmbeddings

    api_key = settings.embedding_api_key or settings.openai_api_key
    base_url = settings.embedding_base_url or settings.openai_base_url
    if not api_key:
        raise ValueError(
            "EMBEDDING_API_KEY / OPENAI_API_KEY 均未配置，无法使用 OpenAI 兼容嵌入。"
            "请在 .env 中填写，或将 EMBEDDING_PROVIDER 设为 ollama。"
        )
    return OpenAIEmbeddings(
        model=settings.embedding_model_openai,
        api_key=api_key,
        base_url=base_url,
        # 不做 tiktoken 分块（OpenAI 专属逻辑）：非 OpenAI 兼容端只收原始字符串，
        # 且 token 数组会让智谱等接口直接 404
        check_embedding_ctx_length=False,
    )


def _build_ollama():
    """构建本地 Ollama 嵌入模型（先 ollama pull nomic-embed-text）。"""
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=settings.embedding_model_ollama,
        base_url=settings.ollama_base_url,
    )


def embedding_provider() -> str:
    """生效的嵌入提供方：EMBEDDING_PROVIDER 优先，留空跟随 LLM_PROVIDER。"""
    return settings.embedding_provider or settings.provider


def model_tag() -> str:
    """当前嵌入配置的指纹（提供方:模型名）。

    供向量库的幂等入库使用 —— 语料没变但换了嵌入模型时，旧向量必须作废重嵌入，
    否则不同模型的向量混在一个空间里检索结果完全不可信。
    """
    if embedding_provider() == "ollama":
        return f"ollama:{settings.embedding_model_ollama}"
    return f"openai:{settings.embedding_model_openai}"


def get_embeddings(provider: str | None = None):
    """构建嵌入实例。

    Args:
        provider: 指定提供方覆盖配置；None 则用 embedding_provider()。
    """
    provider = (provider or embedding_provider()).lower()
    if provider == "ollama":
        return _build_ollama()
    if provider == "openai":
        return _build_openai()
    raise ValueError(
        f"未知的 EMBEDDING_PROVIDER: {provider}（仅支持 openai / ollama）"
    )
