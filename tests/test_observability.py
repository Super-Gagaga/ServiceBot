"""observability 单测：JSONL 落盘 / run_id 去重 / token 提取 / 节点耗时。

conftest 已把 LOG_DIR 指向临时目录，这里直接断言 servicebot.jsonl 内容。
"""
from __future__ import annotations

import json
import os
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from servicebot.config import settings
from servicebot.observability import CallLogHandler, get_logger, log_event


def _records() -> list[dict]:
    path = os.path.join(settings.log_dir, "servicebot.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_llm_events_written_with_usage_and_dedup():
    h = CallLogHandler()
    rid = str(uuid.uuid4())
    msgs = [[HumanMessage(content="我的订单 ORD-1001 什么时候发货")]]

    # 同一 run 双发（factory 构造参数 + graph config 两处挂载的场景）→ 去重
    h.on_chat_model_start(
        None, msgs, run_id=rid, metadata={"thread_id": "t-1"},
        invocation_params={"model": "glm-4-flash"},
    )
    h.on_chat_model_start(
        None, msgs, run_id=rid, invocation_params={"model": "glm-4-flash"},
    )
    resp = LLMResult(generations=[[ChatGeneration(message=AIMessage(
        content="已为您查询物流",
        usage_metadata={"input_tokens": 5, "output_tokens": 7, "total_tokens": 12},
    ))]])
    h.on_llm_end(resp, run_id=rid)
    h.on_llm_end(resp, run_id=rid)

    starts = [r for r in _records()
              if r["event"] == "llm_start" and r.get("run_id") == rid]
    ends = [r for r in _records()
            if r["event"] == "llm_end" and r.get("run_id") == rid]
    assert len(starts) == 1 and len(ends) == 1

    s, e = starts[0], ends[0]
    assert s["model"] == "glm-4-flash"
    assert s["thread_id"] == "t-1"
    assert "ORD-1001" in s["prompt_preview"]
    assert e["tokens_in"] == 5 and e["tokens_out"] == 7 and e["tokens_total"] == 12
    assert isinstance(e["latency_ms"], (int, float)) and e["latency_ms"] >= 0


def test_llm_events_without_usage_omit_fields():
    """FakeLLM / 部分接口不回 usage_metadata：字段优雅缺省，不报错。"""
    h = CallLogHandler()
    rid = str(uuid.uuid4())
    h.on_chat_model_start(None, [[HumanMessage(content="hi")]], run_id=rid)
    h.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=rid,
    )
    ends = [r for r in _records()
            if r["event"] == "llm_end" and r.get("run_id") == rid]
    assert len(ends) == 1
    assert "tokens_total" not in ends[0]
    assert ends[0]["response_preview"] == "ok"


def test_chain_end_with_latency_and_name():
    h = CallLogHandler()
    rid = str(uuid.uuid4())
    h.on_chain_start(
        None, {"user_input": "x"}, run_id=rid,
        name="classify_intent", metadata={"thread_id": "t-2"},
    )
    h.on_chain_end({"intent": "order_query", "__pregel_scratchpad": object()},
                   run_id=rid)
    recs = [r for r in _records()
            if r["event"] == "chain_end" and r.get("run_id") == rid]
    assert len(recs) == 1
    r = recs[0]
    assert r["run_name"] == "classify_intent"
    assert r["thread_id"] == "t-2"
    assert r["latency_ms"] >= 0
    assert r["outputs_keys"] == ["intent"]  # 双下划线开头的内部键被剔除


def test_log_event_json_roundtrip():
    log_event(get_logger("test"), "custom_event", foo="bar", n=3)
    recs = [r for r in _records()
            if r["event"] == "custom_event" and r.get("foo") == "bar"]
    assert recs and recs[-1]["n"] == 3
