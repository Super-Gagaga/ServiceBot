"""状态定义 —— AgentState 与结构化输出模型。

设计要点：
- AgentState 是 LangGraph 在各节点间传递的"工作内存"（TypedDict）。
- IntentResult / Entities 是给 LLM 的结构化输出契约（Pydantic），
  由 llm.structured.structured_output() 校验产出。
"""
from __future__ import annotations

from typing import Optional, TypedDict

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# 结构化输出契约
# --------------------------------------------------------------------------- #
class IntentResult(BaseModel):
    """意图分类结果。"""

    intent: str = Field(
        description="用户问题类型，取值之一：consultation(咨询) / complaint(投诉) / suggestion(建议)"
    )
    confidence: float = Field(
        description="分类置信度 0.0~1.0，越接近 1 越确信"
    )
    severity: str = Field(
        description="问题严重度，取值之一：low(低) / medium(中) / high(高)"
    )
    needs_human: bool = Field(
        description="是否需要转人工处理。涉及大额索赔、情绪激动、系统级故障、法律威胁、"
        "或问题超出客服知识范围时为 true"
    )
    reason: str = Field(description="简要说明分类与是否转人工的依据（中文）")


class Entities(BaseModel):
    """从用户消息中抽取的关键实体。缺失字段填 null。"""

    order_id: Optional[str] = Field(
        default=None, description="订单号，如 ORD-1001；若无则 null"
    )
    product: Optional[str] = Field(
        default=None, description="提及的商品名称；若无则 null"
    )
    description: Optional[str] = Field(
        default=None, description="一句话概括用户的问题/诉求；若无则 null"
    )
    contact: Optional[str] = Field(
        default=None, description="用户留下的联系方式（手机/邮箱）；若无则 null"
    )


# --------------------------------------------------------------------------- #
# LangGraph 工作状态
# --------------------------------------------------------------------------- #
class AgentState(TypedDict, total=False):
    """各节点共享的状态字典。

    LangGraph 会在每次节点返回后用返回值更新对应字段（reducer 默认覆盖）。
    """

    messages: list               # 对话历史（HumanMessage / AIMessage）
    user_input: str              # 当前轮用户输入
    ticket_no: Optional[str]     # 工单号
    intent: Optional[IntentResult]
    entities: Optional[Entities]
    needs_human: bool            # 是否转人工（路由用）
    order_ctx: Optional[dict]    # 订单上下文（查库得到）
    kb_context: Optional[list]   # RAG 检索到的知识库条目（供回复引用）
    reply: Optional[str]         # 最终回复内容
    handled_by: Optional[str]    # 实际处理支路标记："human"=人工（finalize 据此流转状态）
    status: Optional[str]        # 当前工单状态
