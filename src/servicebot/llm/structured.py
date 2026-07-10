"""结构化输出 —— 手动 JSON 方案（最鲁棒，兼容所有模型）。

为什么不用 llm.with_structured_output(...)？
  - json_schema(默认)  : 智谱 GLM 报 "This response_format type is unavailable now"
  - function_calling   : thinking 模型报 "Thinking mode does not support this tool_choice"
  - json_mode          : 部分弱模型返回不完整 JSON

手动方案：把 schema 写进 prompt，让模型返回纯 JSON 文本，再解析 + pydantic 校验，
不依赖 response_format / tool_choice，兼容 GLM / DeepSeek / Ollama / thinking 模型。
失败时追加纠错提示重试，仍失败则抛最后一次的异常。

从 agent/nodes.py 抽出为独立模块的原因：它是不依赖 LangGraph 的通用能力，
可脱离图做单元测试，也便于其他场景复用。
"""
from __future__ import annotations

import json
import re
from typing import Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from servicebot.llm.factory import current_llm

T = TypeVar("T", bound=BaseModel)


def _schema_instruction(schema: Type[BaseModel]) -> str:
    """从 Pydantic 模型生成字段说明，供 prompt 使用。"""
    props = schema.model_json_schema().get("properties", {})
    lines = ["{"]
    for name, info in props.items():
        desc = (info.get("description") or name).strip()
        lines.append(f'  "{name}": {desc}')
    lines.append("}")
    return "\n".join(lines)


def _extract_json(text: str) -> dict | None:
    """鲁棒地从模型输出中提取 JSON 对象。

    处理：纯 JSON、```json``` 代码块、JSON 前后有额外文字、嵌套花括号。
    """
    if not isinstance(text, str):
        return None
    text = text.strip()

    # 1. 直接就是合法 JSON
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # 2. 去掉 ```json ... ``` 代码块包裹
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass

    # 3. 按花括号配对抓取第一个完整 {...} 块
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except Exception:
                        break
    return None


def structured_output(
    schema: Type[T], system_prompt: str, user_text: str, retries: int = 1
) -> T:
    """让 LLM 按 schema 返回结构化对象（手动 JSON 方案）。

    Args:
        schema: 目标 Pydantic 模型类。
        system_prompt: 业务系统提示词。
        user_text: 用户输入。
        retries: 解析/校验失败时的重试次数。
    """
    instruction = _schema_instruction(schema)
    full_system = (
        f"{system_prompt}\n\n"
        "请严格只返回一个 JSON 对象，必须包含下面全部字段（缺失也要补全，不要省略），"
        "字段值要符合说明要求。不要返回 markdown 代码块，不要任何解释文字：\n"
        f"{instruction}"
    )

    last_err = None
    messages = [
        SystemMessage(content=full_system),
        HumanMessage(content=user_text),
    ]
    for attempt in range(retries + 1):
        raw = current_llm().invoke(messages).content
        data = _extract_json(raw)
        if data is None:
            last_err = ValueError(f"无法解析为 JSON：{str(raw)[:200]}")
        else:
            try:
                return schema.model_validate(data)
            except Exception as e:  # pydantic 校验失败
                last_err = e
        # 失败则追加一条纠错提示，再试
        messages = messages + [
            SystemMessage(
                content=(
                    f"上一次输出无法通过校验：{last_err}。"
                    "请重新只返回一个完整、合法的 JSON 对象，包含全部字段。"
                )
            )
        ]
    raise last_err
