"""路由规则测试 —— 转人工分流是纯函数，零 LLM 成本覆盖。"""
from __future__ import annotations

from servicebot.agent.nodes import route
from servicebot.agent.state import IntentResult
from servicebot.config import settings


def _intent(**kw) -> IntentResult:
    defaults = dict(
        intent="consultation", confidence=0.95, severity="low",
        needs_human=False, reason="测试",
    )
    defaults.update(kw)
    return IntentResult(**defaults)


def _state(intent: IntentResult, needs_human: bool | None = None) -> dict:
    # 真实流程中 classify_intent 会同时写入 state["needs_human"]；
    # 未显式覆盖时从 intent 派生，保持与图内行为一致。
    s = {"intent": intent, "needs_human": intent.needs_human}
    if needs_human is not None:
        s["needs_human"] = needs_human
    return s


def test_model_flag_routes_to_human():
    assert route(_state(_intent(needs_human=True))) == "human"


def test_high_severity_routes_to_human():
    assert route(_state(_intent(severity="high"))) == "human"


def test_low_confidence_routes_to_human():
    assert route(_state(_intent(confidence=0.3))) == "human"


def test_normal_case_routes_to_auto():
    assert route(_state(_intent())) == "auto"


def test_confidence_threshold_boundary(monkeypatch):
    monkeypatch.setattr(settings, "confidence_threshold", 0.9)
    # 0.85 < 0.9 → 转人工
    assert route(_state(_intent(confidence=0.85))) == "human"
    # 0.95 ≥ 0.9 → 自动
    assert route(_state(_intent(confidence=0.95))) == "auto"
