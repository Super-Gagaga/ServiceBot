"""_extract_json / structured_output 的纯函数测试（不调真实 LLM）。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from servicebot.llm import structured
from servicebot.llm.structured import _extract_json, _schema_instruction, structured_output


class _Demo(BaseModel):
    name: str
    age: int


# ----------------------- _extract_json ----------------------- #
def test_extract_pure_json():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_code_block():
    text = '好的，结果如下：\n```json\n{"a": 1, "b": {"c": 2}}\n```'
    assert _extract_json(text) == {"a": 1, "b": {"c": 2}}


def test_extract_json_with_surrounding_text():
    text = '根据分析，我的回答是 {"intent": "投诉", "severity": "high"} 以上。'
    assert _extract_json(text) == {"intent": "投诉", "severity": "high"}


def test_extract_nested_braces():
    text = '前缀 {"outer": {"inner": 1}} 尾缀'
    assert _extract_json(text) == {"outer": {"inner": 1}}


def test_extract_invalid_returns_none():
    assert _extract_json("完全没有 JSON 的文本") is None
    assert _extract_json("") is None
    assert _extract_json("[1, 2, 3]") is None  # 数组不是 dict


# ----------------------- _schema_instruction ----------------------- #
def test_schema_instruction_contains_all_fields():
    instruction = _schema_instruction(_Demo)
    assert '"name"' in instruction
    assert '"age"' in instruction


# ----------------------- structured_output（FakeLLM） ----------------------- #
class FakeLLM:
    """按脚本顺序返回 .content 的假模型。"""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)

    def invoke(self, messages):
        return SimpleNamespace(content=self._responses.pop(0))


def test_structured_output_parses_plain_json(monkeypatch):
    monkeypatch.setattr(structured, "current_llm", lambda: FakeLLM(['{"name": "张三", "age": 30}']))
    obj = structured_output(_Demo, "系统提示", "用户输入")
    assert obj.name == "张三" and obj.age == 30


def test_structured_output_retries_on_bad_output(monkeypatch):
    # 第一次输出垃圾，纠错重试后返回合法 JSON → 应成功
    fake = FakeLLM(["抱歉我不知道说什么", '{"name": "李四", "age": 25}'])
    monkeypatch.setattr(structured, "current_llm", lambda: fake)
    obj = structured_output(_Demo, "系统提示", "用户输入", retries=1)
    assert obj.name == "李四"


def test_structured_output_raises_after_retries(monkeypatch):
    monkeypatch.setattr(structured, "current_llm", lambda: FakeLLM(["垃圾输出", "还是垃圾"]))
    with pytest.raises(Exception):
        structured_output(_Demo, "系统提示", "用户输入", retries=1)
