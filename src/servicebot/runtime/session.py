"""对话运行时 —— 封装「跑一轮对话 + 处理人工接管」的两段式逻辑。

原生 HITL 的执行模型：
  1. start_turn(user_input)：开新线程跑图。若命中 human_handoff 的 interrupt，
     图会暂停，返回 handoff payload（交给真人客服的工单上下文）。
  2. resume(thread_id, reply)：真人回复后，用 Command(resume=reply) 恢复执行，
     图跑完剩余节点（finalize）。

CLI 和 Streamlit 共用这两个函数，差异只在"怎么收集真人回复"。
"""
from __future__ import annotations

import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from servicebot.agent import graph as graph_mod
from servicebot.config import current_model_name, settings
from servicebot.observability import get_callback_handler, get_logger, log_event

_RECURSION_LIMIT = 25
_log = get_logger("session")


def _config(thread_id: str, source: str) -> dict:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": _RECURSION_LIMIT,
        # callbacks：本地结构化日志的节点级耗时；同一 handler 实例也挂在
        # LLM 构造上（factory），双发事件由 run_id 去重。
        # tags/metadata：LangSmith trace 的过滤维度（未开启时零开销）。
        "callbacks": [get_callback_handler()],
        "tags": ["servicebot", f"source:{source}"],
        "metadata": {
            "thread_id": thread_id,
            "provider": settings.provider,
            "model": current_model_name(),
            "source": source,
        },
    }


def _interrupt_payload(app, config) -> dict | None:
    """若图暂停在 interrupt，返回其 payload；否则返回 None。"""
    state = app.get_state(config)
    if not state or not state.next:
        return None
    for task in state.tasks:
        if getattr(task, "interrupts", None):
            return task.interrupts[0].value
    return None


def start_turn(user_input: str, source: str = "api") -> dict:
    """开始一轮对话。

    Args:
        user_input: 用户消息。
        source: 调用入口标识（"cli" / "streamlit" / "api"），
            仅用于日志与 LangSmith trace 过滤，不影响行为。

    Returns:
        {
          "state": <最终/当前 state dict>,
          "thread_id": <本次线程 id（resume 时要用）>,
          "handoff": <人工接管 payload 或 None>,
        }
    handoff 非 None 表示图已暂停在 human_handoff，等待真人回复。
    """
    app = graph_mod.get_app()
    thread_id = str(uuid.uuid4())
    config = _config(thread_id, source)
    log_event(_log, "turn_start", thread_id=thread_id, source=source,
              input_preview=user_input[:80])
    initial = {
        "user_input": user_input,
        "messages": [HumanMessage(content=user_input)],
    }
    app.invoke(initial, config=config)
    payload = _interrupt_payload(app, config)
    state_values = app.get_state(config).values or {}
    log_event(_log, "turn_end", thread_id=thread_id, source=source,
              ticket_no=state_values.get("ticket_no"),
              status=state_values.get("status"),
              handoff=bool(payload))
    return {"state": state_values, "thread_id": thread_id, "handoff": payload}


def resume(thread_id: str, human_reply: str, source: str = "api") -> dict:
    """用真人回复恢复暂停的图。

    Returns: 同 start_turn 的结构。handoff 一般为 None（除非又触发人工，本流程不会）。
    """
    # 防御：resume 值不能为 None/空串，否则 langgraph 内部处理会抛底层错误。
    if not isinstance(human_reply, str) or not human_reply.strip():
        human_reply = "您好，您的问题已收到，专属客服将在 1 小时内与您联系，请保持电话畅通。"
    app = graph_mod.get_app()
    config = _config(thread_id, source)
    log_event(_log, "resume", thread_id=thread_id, source=source,
              reply_preview=human_reply[:80])
    app.invoke(Command(resume=human_reply), config=config)
    payload = _interrupt_payload(app, config)
    state_values = app.get_state(config).values or {}
    log_event(_log, "turn_end", thread_id=thread_id, source=source,
              ticket_no=state_values.get("ticket_no"),
              status=state_values.get("status"),
              handoff=bool(payload), resumed=True)
    return {"state": state_values, "thread_id": thread_id, "handoff": payload}


def run_turn_sync(user_input: str, on_handoff, source: str = "api") -> dict:
    """同步版：遇到人工接管时调用 on_handoff(payload) -> str 获取真人回复。

    适合 CLI（可阻塞读输入）。Streamlit 因 rerun 机制需分别用 start_turn/resume。
    返回最终的 state dict。
    """
    result = start_turn(user_input, source=source)
    while result["handoff"] is not None:
        reply = on_handoff(result["handoff"])
        result = resume(result["thread_id"], reply, source=source)
    return result["state"]
