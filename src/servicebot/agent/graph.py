"""LangGraph 工作流组装。

拓扑：
  START → classify_intent → extract_entities → create_ticket → route(条件)
                                                            ├─ "auto"  → generate_reply
                                                            └─ "human" → human_handoff
                  generate_reply / human_handoff → finalize → END

要点：
- 用 StateGraph 串联节点，route 作为条件边做分流。
- LLM 实例延迟创建（llm.factory.init_llm），首次构建 / /switch 切换时才实例化，
  这样模型未配置时模块仍可导入，运行时报清晰错误。
"""
from __future__ import annotations

import os
import sqlite3

from langgraph.graph import END, START, StateGraph

from servicebot.agent import nodes
from servicebot.agent.state import AgentState
from servicebot.config import settings
from servicebot.llm.factory import init_llm  # noqa: F401  （re-export 供外部触发）

# 检查点存储：HITL 的 interrupt/resume 依赖它保存暂停时的图状态。
# 用 SqliteSaver 持久化到本地 SQLite —— 中断状态跨进程重启存活（如 Streamlit 重开），
# 生产多实例部署可再换 PostgresSaver（接口一致）。
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

# 显式允许 checkpoint 序列化 agent.state 模块里的两个 Pydantic 类型，
# 否则 langgraph 会告警 "Deserializing unregistered types"（未来版本会报错）。
_serializer = JsonPlusSerializer(
    allowed_msgpack_modules=[
        ("servicebot.agent.state", "IntentResult"),
        ("servicebot.agent.state", "Entities"),
    ]
)

# 不用 SqliteSaver.from_conn_string()：它是 context manager，适合短命脚本；
# 这里的 saver 是长生命周期模块级单例（Streamlit rerun / CLI 全程复用，
# rebuild() 热切换模型也复用），因此手工建连接 + setup() 建表（幂等）。
# check_same_thread=False：Streamlit 每个浏览器会话跑在不同线程，
# SqliteSaver 内部自带锁保证线程安全（与 ticketing.repository 的做法一致）。
_dir = os.path.dirname(settings.checkpoint_db_path)
if _dir:
    os.makedirs(_dir, exist_ok=True)
_checkpoint_conn = sqlite3.connect(settings.checkpoint_db_path, check_same_thread=False)
_checkpointer = SqliteSaver(_checkpoint_conn, serde=_serializer)
_checkpointer.setup()


def build_graph():
    """构建并编译工作流（带 checkpointer，支持原生 HITL）。

    每次调用会重新实例化共享 LLM（从而应用最新的 provider 设置）。
    """
    # 重新初始化共享 LLM（响应 /switch 热切换）
    init_llm()

    g = StateGraph(AgentState)

    # 注册节点
    g.add_node("classify_intent", nodes.classify_intent)
    g.add_node("extract_entities", nodes.extract_entities)
    g.add_node("create_ticket", nodes.create_ticket)
    g.add_node("generate_reply", nodes.generate_reply)
    g.add_node("human_handoff", nodes.human_handoff)
    g.add_node("finalize", nodes.finalize)

    # 线性边
    g.add_edge(START, "classify_intent")
    g.add_edge("classify_intent", "extract_entities")
    g.add_edge("extract_entities", "create_ticket")

    # 条件边：分流到自动回复 / 人工兜底
    g.add_conditional_edges(
        "create_ticket",
        nodes.route,
        {
            "auto": "generate_reply",
            "human": "human_handoff",
        },
    )

    # 两条支路汇入收尾
    g.add_edge("generate_reply", "finalize")
    g.add_edge("human_handoff", "finalize")
    g.add_edge("finalize", END)

    # 带 checkpointer 编译，interrupt 才能暂停/resume
    return g.compile(checkpointer=_checkpointer)


# 已编译的图实例（延迟构建：首次 get_app() 时创建，避免导入即要求模型就绪）
_app = None


def get_app():
    """获取已编译的图；首次调用时构建（此时才需要模型配置就绪）。"""
    global _app
    if _app is None:
        _app = build_graph()
    return _app


def rebuild():
    """模型切换后重建图。"""
    global _app
    _app = build_graph()
    return _app
