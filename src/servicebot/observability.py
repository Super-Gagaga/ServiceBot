"""可观测性 —— 本地结构化日志（JSON Lines）+ LangSmith 追踪注入点。

两层设计：
- 本地（离线可用，零账号依赖）：
    * setup_logging() 把 servicebot 命名空间配置成 JSON Lines 文件日志
      （默认 var/logs/servicebot.jsonl，按大小轮转），控制台只出 WARNING，
      不污染 CLI / Streamlit 的界面输出。
    * CallLogHandler 以 langchain callback 记录每次 LLM 调用（模型 / 耗时 /
      token 用量 / 输入输出摘要）与图节点耗时，挂在两处：
        1) llm.factory 构建模型时 —— 覆盖应用与评测脚本的全部 LLM 调用；
        2) runtime.session._config() —— 额外获得 graph / 节点级耗时。
      同一实例挂两处时同一 run 的事件会双发，按 run_id 去重（见 _begin）。
- 云端：LangSmith 仅靠 .env 的 LANGSMITH_* 环境变量开启，langchain /
  langgraph 自动埋点（本模块无需为此写代码）；session._config() 附带的
  metadata / tags 让 trace 可按 thread_id / 模型 / 入口过滤。
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from servicebot.config import settings

_PREVIEW_LEN = 120

_configured = False
_configured_lock = threading.Lock()


class _JsonFormatter(logging.Formatter):
    """把 LogRecord 序列化成单行 JSON；结构化字段经 log_event(extra) 传入。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging() -> None:
    """初始化 servicebot 日志（幂等；首次 get_logger 时自动调用）。"""
    global _configured
    if _configured:
        return
    with _configured_lock:
        if _configured:
            return
        os.makedirs(settings.log_dir, exist_ok=True)
        root = logging.getLogger("servicebot")
        root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
        file_handler = logging.handlers.RotatingFileHandler(
            os.path.join(settings.log_dir, "servicebot.jsonl"),
            maxBytes=10 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(_JsonFormatter())
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(logging.WARNING)
        console.setFormatter(logging.Formatter("%(levelname)s [%(name)s] %(message)s"))
        root.handlers = [file_handler, console]
        root.propagate = False
        _configured = True


def get_logger(name: str) -> logging.Logger:
    """取 servicebot.<name> 日志器（首次调用自动初始化）。"""
    setup_logging()
    return logging.getLogger(f"servicebot.{name}")


def log_event(
    logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any
) -> None:
    """写一条结构化日志：event 为事件名，fields 全部并入 JSON 记录。"""
    logger.log(level, event, extra={"fields": fields})


def _preview(text: Any, limit: int = _PREVIEW_LEN) -> str | None:
    """内容摘要：截断 + 压平换行，用于在日志里辨认调用内容。"""
    if text is None:
        return None
    s = str(text).replace("\r", " ").replace("\n", " ").strip()
    return s[:limit] + ("…" if len(s) > limit else "")


class CallLogHandler(BaseCallbackHandler):
    """把 LLM / 图节点的回调事件写成结构化日志。

    计时与去重共用一张 run_id 表：on_*_start 登记（重复出现即双发事件，
    直接丢弃），on_*_end 取出并计算耗时；因此同一 run 无论被回调几次，
    日志里只落一对 start/end 记录。
    """

    def __init__(self) -> None:
        self._log = get_logger("callbacks")
        self._lock = threading.Lock()
        # run_id -> (perf_counter 起点, start 时拿到的信息)
        self._starts: dict[str, tuple[float, dict[str, Any]]] = {}

    # ------------------------- 计时 / 去重 ------------------------- #

    def _begin(self, run_id: Any, info: dict[str, Any] | None = None) -> dict | None:
        """登记起点，返回 info；run_id 已存在（双发）返回 None。"""
        rid = str(run_id)
        with self._lock:
            if rid in self._starts:
                return None
            entry = (time.perf_counter(), info or {})
            self._starts[rid] = entry
            return entry[1]

    def _finish(self, run_id: Any) -> tuple[float, dict] | None:
        """取出起点，返回 (耗时 ms, info)；没有起点（双发/漏 start）返回 None。"""
        rid = str(run_id)
        with self._lock:
            entry = self._starts.pop(rid, None)
        if entry is None:
            return None
        t0, info = entry
        return round((time.perf_counter() - t0) * 1000, 1), info

    @staticmethod
    def _thread_id(metadata: Any) -> str | None:
        m = metadata if isinstance(metadata, dict) else {}
        return m.get("thread_id") or m.get("langgraph_thread_ts")

    # ------------------------- LLM 事件 ------------------------- #

    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None,
        tags=None, metadata=None, **kwargs
    ) -> None:
        info = self._begin(run_id)
        if info is None:
            return
        params = kwargs.get("invocation_params") or {}
        model = params.get("model") or params.get("model_name") or "unknown"
        prompt = ""
        try:
            flat = [m for group in messages for m in group]
            prompt = flat[-1].content if flat else ""
        except Exception:
            pass
        log_event(
            self._log, "llm_start", model=model, run_id=str(run_id),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            thread_id=self._thread_id(metadata),
            prompt_preview=_preview(prompt),
        )

    def on_llm_end(
        self, response, *, run_id, parent_run_id=None, **kwargs
    ) -> None:
        finished = self._finish(run_id)
        if finished is None:
            return
        latency_ms, _info = finished
        usage: dict[str, Any] = {}
        preview = None
        try:
            gens = response.generations
            # 真实回调链给 on_llm_end 的是 LLMResult（generations 嵌套两层）；
            # 直接传 ChatResult 时是扁平一层，两种形状都兼容
            gen = gens[0][0] if isinstance(gens[0], (list, tuple)) else gens[0]
            msg = getattr(gen, "message", None)
            um = getattr(msg, "usage_metadata", None)
            if isinstance(um, dict):
                usage = {
                    "tokens_in": um.get("input_tokens"),
                    "tokens_out": um.get("output_tokens"),
                    "tokens_total": um.get("total_tokens"),
                }
            else:
                # 旧式 token_usage（部分 OpenAI 兼容接口经 generation_info 透出）
                info = getattr(gen, "generation_info", None) or {}
                tu = (
                    info.get("token_usage")
                    or (getattr(response, "llm_output", None) or {}).get("token_usage")
                    or {}
                )
                usage = {
                    "tokens_in": tu.get("prompt_tokens"),
                    "tokens_out": tu.get("completion_tokens"),
                    "tokens_total": tu.get("total_tokens"),
                }
            # 没拿到的用量字段整体缺省，不往日志里写 null
            usage = {k: v for k, v in usage.items() if v is not None}
            preview = _preview(getattr(msg, "content", None))
        except Exception:
            pass
        log_event(
            self._log, "llm_end", run_id=str(run_id), latency_ms=latency_ms,
            response_preview=preview, **usage,
        )

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        finished = self._finish(run_id)
        if finished is None:
            return
        latency_ms, _info = finished
        log_event(
            self._log, "llm_error", run_id=str(run_id), latency_ms=latency_ms,
            error=_preview(repr(error), 200), level=logging.WARNING,
        )

    # ------------------------- 图 / 节点事件 ------------------------- #

    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None,
        tags=None, metadata=None, **kwargs
    ) -> None:
        # 只登记计时起点，不落 start 记录（节点事件的价值在耗时，见 on_chain_end）
        meta = metadata if isinstance(metadata, dict) else {}
        self._begin(
            run_id,
            {
                "name": kwargs.get("name") or meta.get("langgraph_node") or "chain",
                "thread_id": self._thread_id(metadata),
            },
        )

    def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs) -> None:
        finished = self._finish(run_id)
        if finished is None:
            return
        latency_ms, info = finished
        out_keys = None
        try:
            if isinstance(outputs, dict):
                out_keys = sorted(k for k in outputs.keys() if not k.startswith("__"))
        except Exception:
            pass
        log_event(
            self._log, "chain_end", run_name=str(info.get("name")),
            run_id=str(run_id), thread_id=info.get("thread_id"),
            latency_ms=latency_ms, outputs_keys=out_keys,
        )


_handler: CallLogHandler | None = None


def get_callback_handler() -> CallLogHandler:
    """共享单例：factory 与 session 两处必须挂同一实例，run_id 去重才生效。"""
    global _handler
    if _handler is None:
        _handler = CallLogHandler()
    return _handler
