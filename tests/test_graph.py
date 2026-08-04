"""图集成测试 —— 用 FakeLLM 走通自动回复与 HITL 两条路径（不调真实模型）。

要点：
- monkeypatch 掉 graph.init_llm，阻止 build_graph 创建真实模型；
- 把 llm.factory._llm 换成 FakeLLM（节点经 current_llm() 取用的就是它）；
- HITL 路径验证 interrupt 暂停 → resume 恢复 → 状态机 pending_human → resolved。
"""
from __future__ import annotations

from types import SimpleNamespace

from servicebot.agent import graph as graph_mod
from servicebot.llm import factory
from servicebot.runtime import session
from servicebot.ticketing import repository


class FakeLLM:
    """按脚本顺序返回 .content 的假聊天模型。"""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)

    def invoke(self, messages):
        return SimpleNamespace(content=self._responses.pop(0))


_INTENT_AUTO = (
    '{"intent": "consultation", "confidence": 0.95, "severity": "low",'
    ' "needs_human": false, "reason": "常规物流咨询"}'
)
_INTENT_HUMAN = (
    '{"intent": "complaint", "confidence": 0.9, "severity": "high",'
    ' "needs_human": true, "reason": "数据丢失且要求赔偿"}'
)
_ENTITIES = (
    '{"order_id": "ORD-1001", "product": "无线蓝牙耳机",'
    ' "description": "查询物流进度", "contact": null}'
)


def _setup(monkeypatch, responses):
    monkeypatch.setattr(graph_mod, "init_llm", lambda: None)  # 阻止真实模型创建
    monkeypatch.setattr(factory, "_llm", FakeLLM(responses))
    graph_mod.rebuild()


def test_auto_reply_path(monkeypatch):
    """咨询类消息 → 建单 → 自动回复 → auto_resolved。"""
    _setup(monkeypatch, [_INTENT_AUTO, _ENTITIES, "亲，您的订单预计今日送达~"])

    result = session.start_turn("我的订单 ORD-1001 还没到，想问下物流进度")

    assert result["handoff"] is None
    state = result["state"]
    assert state["ticket_no"].startswith("T-")
    assert state["reply"] == "亲，您的订单预计今日送达~"
    assert state["status"] == "auto_resolved"
    # 订单上下文已查库注入
    assert state["order_ctx"]["product"] == "无线蓝牙耳机"
    # 落库校验
    ticket = repository.get_ticket(state["ticket_no"])
    assert ticket["status"] == "auto_resolved"
    assert ticket["order_id"] == "ORD-1001"


def test_hitl_path_interrupt_and_resume(monkeypatch):
    """高风险消息 → interrupt 暂停 → 真人回复 resume → resolved。"""
    _setup(monkeypatch, [_INTENT_HUMAN, _ENTITIES])

    result = session.start_turn("你们系统把我三年数据全弄丢了！！必须赔偿！！！")

    # 图应暂停在 human_handoff，拿到工单上下文 payload
    assert result["handoff"] is not None
    payload = result["handoff"]
    assert payload["severity"] == "high"
    assert payload["ticket_no"].startswith("T-")
    # 此刻工单应为待人工
    assert repository.get_ticket(payload["ticket_no"])["status"] == "pending_human"

    # 真人回复 → resume
    final = session.resume(result["thread_id"], "我是专属客服，已在加急处理您的数据恢复。")
    state = final["state"]
    assert state["reply"].startswith("我是专属客服")
    assert state["status"] == "resolved"
    assert repository.get_ticket(payload["ticket_no"])["status"] == "resolved"


def test_compensation_keyword_forces_high(monkeypatch):
    """硬性兜底：即便模型漏判，'赔偿'关键词也强制 severity=high。"""
    from servicebot.agent.nodes import classify_intent

    # 模型无视提示词，错误地返回 medium / 不转人工
    leaked = (
        '{"intent": "complaint", "confidence": 0.9, "severity": "medium",'
        ' "needs_human": false, "reason": "普通质量投诉"}'
    )
    _setup(monkeypatch, [leaked])

    out = classify_intent({"user_input": "耳机有杂音，要求赔偿"})
    assert out["intent"].severity == "high"  # 被代码层强制修正


def test_greeting_auto_reply_despite_low_confidence(monkeypatch):
    """回归：纯寒暄（你好）模型给低置信度 0.3 < 阈值，曾被误转人工。
    硬放行兜底应强制 confidence≥0.95 → 走自动回复，不触发 interrupt。"""
    low_conf_greeting = (
        '{"intent": "consultation", "confidence": 0.3, "severity": "low",'
        ' "needs_human": false, "reason": "用户仅发送问候语，无具体诉求"}'
    )
    empty_entities = '{"order_id": null, "product": null, "description": null, "contact": null}'
    _setup(monkeypatch, [low_conf_greeting, empty_entities, "亲，您好！请问有什么可以帮您~"])

    result = session.start_turn("你好")

    assert result["handoff"] is None  # 不再误转人工
    state = result["state"]
    assert state["status"] == "auto_resolved"
    assert repository.get_ticket(state["ticket_no"])["status"] == "auto_resolved"


def test_low_confidence_handoff_finalizes_resolved(monkeypatch):
    """回归：非寒暄输入低置信度 → route 走人工支路（needs_human 仍为 false）。
    finalize 曾按 needs_human 误判自动支路，尝试 pending_human→auto_resolved 崩溃；
    现应按实际路径（handled_by=human）正确落 resolved。"""
    low_conf_vague = (
        '{"intent": "consultation", "confidence": 0.3, "severity": "low",'
        ' "needs_human": false, "reason": "用户意图不明确"}'
    )
    _setup(monkeypatch, [low_conf_vague, _ENTITIES])

    result = session.start_turn("呃，那个，我也说不太清楚")

    assert result["handoff"] is not None  # 低置信度仍应转人工（行为不变）
    final = session.resume(result["thread_id"], "您好，能具体描述一下您遇到的问题吗？")
    assert final["state"]["status"] == "resolved"
    assert repository.get_ticket(result["handoff"]["ticket_no"])["status"] == "resolved"
