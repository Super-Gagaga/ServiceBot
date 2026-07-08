"""模型抽象层 —— 按配置返回可用的 LLM。

两种后端：
- openai : OpenAI 兼容接口（智谱 GLM / DeepSeek / OpenAI 等），用 langchain_openai.ChatOpenAI
- ollama : 本地 Ollama，用 langchain_ollama.ChatOllama

两者都返回 langchain_core.language_models.chat.BaseChatModel，
因此上层（节点 / structured_output）完全一致，可一键切换。

实例管理：
- init_llm() 在首次构建图 / /switch 热切换时被调用，产出模块级共享实例；
- current_llm() 供节点与结构化输出取用，未初始化时报清晰错误。
  这样模型未配置时模块仍可导入，便于测试非 LLM 部分。
"""
from __future__ import annotations

from servicebot.config import settings
from servicebot.observability import get_callback_handler, get_logger, log_event

# 模块级共享 LLM 实例（延迟初始化：由 agent.graph.build_graph() 创建，
# /switch 切换提供方后由 rebuild() 重建）
_llm = None


def _build_openai():
    """构建 OpenAI 兼容模型。"""
    # 延迟导入：未配置 OpenAI 的用户不会因缺包而启动失败
    from langchain_openai import ChatOpenAI

    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY 未配置。请在 .env 中填写，或将 LLM_PROVIDER 设为 ollama。"
        )
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.3,  # 客服场景需要稳定，调低随机性
        callbacks=[get_callback_handler()],  # 结构化调用日志（observability.py）
    )


def _build_ollama():
    """构建本地 Ollama 模型。"""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.3,
        callbacks=[get_callback_handler()],  # 结构化调用日志（observability.py）
    )


def get_llm(provider: str | None = None):
    """获取 LLM 实例。

    Args:
        provider: 指定提供方覆盖全局配置；None 则用 settings.provider。
    """
    provider = (provider or settings.provider).lower()
    if provider == "ollama":
        return _build_ollama()
    if provider == "openai":
        return _build_openai()
    raise ValueError(f"未知的 LLM_PROVIDER: {provider}（仅支持 openai / ollama）")


def init_llm() -> None:
    """（重新）创建模块级共享 LLM 实例。"""
    global _llm
    _llm = get_llm()
    log_event(
        get_logger("llm"), "llm_init",
        provider=settings.provider,
        model=settings.openai_model if settings.provider == "openai"
        else settings.ollama_model,
    )


def current_llm():
    """返回共享 LLM 实例；未初始化说明图还没构建，给出可操作的错误。"""
    if _llm is None:
        raise RuntimeError(
            "LLM 尚未初始化：请先构建图（servicebot.agent.graph.get_app()），"
            "或在测试中手动调用 init_llm() / 赋值 factory._llm。"
        )
    return _llm
