"""会话运行时 —— HITL 两段式封装。

不在 __init__ 里导入 session：它会连带加载 agent.graph（langgraph 较重），
按需 `from servicebot.runtime import session` 触发加载即可。
"""
