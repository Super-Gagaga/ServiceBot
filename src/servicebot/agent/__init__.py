"""Agent 核心 —— LangGraph 编排（状态、提示词、节点、图）。

刻意不在 __init__ 里导入子模块：保持包导入轻量，
让纯逻辑部分（state / prompts）可不依赖 langgraph 单独使用。
"""
