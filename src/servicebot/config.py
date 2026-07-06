"""配置加载 —— 从 .env 读取所有可调参数。

设计要点：
- 集中管理，其他模块统一从 config.settings 取值。
- 支持 CLI 运行时热切换 LLM_PROVIDER（通过 settings.provider setter）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# 加载 .env（不存在则跳过，使用环境变量或默认值）
load_dotenv()


def _get(key: str, default: str = "") -> str:
    """读取环境变量，去掉首尾空白。"""
    return os.getenv(key, default).strip()


@dataclass
class Settings:
    """全局配置。运行时通过 settings.provider = 'ollama' 可热切换模型。"""

    # 模型提供方
    provider: str = _get("LLM_PROVIDER", "openai").lower()

    # OpenAI 兼容接口
    openai_api_key: str = _get("OPENAI_API_KEY")
    openai_base_url: str = _get("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    openai_model: str = _get("OPENAI_MODEL", "glm-4-flash")

    # 本地 Ollama
    ollama_base_url: str = _get("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = _get("OLLAMA_MODEL", "qwen2.5:7b")

    # 业务（运行时产物统一放 var/，与源码分离）
    db_path: str = _get("DB_PATH", "var/tickets.db")
    confidence_threshold: float = float(_get("CONFIDENCE_THRESHOLD", "0.6") or 0.6)

    # LangGraph 检查点库（HITL interrupt/resume 的图状态持久化，与工单库分开）
    checkpoint_db_path: str = _get("CHECKPOINT_DB_PATH", "var/checkpoints.db")

    # 可观测性：结构化日志目录（JSON Lines）与文件日志级别；控制台固定只出 WARNING。
    # LangSmith 追踪不走 Settings，直接用 .env 的 LANGSMITH_* 环境变量开启
    # （那是 langsmith 的原生配置面，运行期动态读取，无需代码接入）。
    log_dir: str = _get("LOG_DIR", "var/logs")
    log_level: str = _get("LOG_LEVEL", "INFO")

    # RAG 检索：auto | vector | tfidf
    #   auto   —— 已建向量库（scripts/build_kb.py 跑过）则用语义检索，否则 TF-IDF；
    #   vector —— 强制向量检索（未入库/嵌入不可用时直接报错，不静默降级）；
    #   tfidf  —— 强制 TF-IDF（离线兜底，测试默认值）
    rag_provider: str = _get("RAG_PROVIDER", "auto").lower()
    # 嵌入提供方：ollama | openai；留空则跟随 LLM_PROVIDER
    embedding_provider: str = _get("EMBEDDING_PROVIDER").lower()
    # openai 兼容嵌入的独立凭证（对话与嵌入可来自不同厂商，如 DeepSeek 对话 + 智谱嵌入）；
    # 留空则回落到 OPENAI_API_KEY / OPENAI_BASE_URL
    embedding_api_key: str = _get("EMBEDDING_API_KEY")
    embedding_base_url: str = _get("EMBEDDING_BASE_URL")
    # openai 兼容嵌入模型（智谱 embedding-3；DeepSeek 无嵌入 API，勿配 DeepSeek）
    embedding_model_openai: str = _get("EMBEDDING_MODEL_OPENAI", "embedding-3")
    # 本地 Ollama 嵌入模型（先 ollama pull nomic-embed-text）
    embedding_model_ollama: str = _get("EMBEDDING_MODEL_OLLAMA", "nomic-embed-text")
    # ChromaDB 持久化目录
    vector_db_path: str = _get("VECTOR_DB_PATH", "var/vector_db")


# 全局单例
settings = Settings()


def current_model_name() -> str:
    """返回当前生效的模型名，用于 UI 展示。"""
    return settings.openai_model if settings.provider == "openai" else settings.ollama_model


def current_provider_name() -> str:
    """返回当前提供方（中文名）。"""
    return "本地 Ollama" if settings.provider == "ollama" else "OpenAI 兼容 API"
