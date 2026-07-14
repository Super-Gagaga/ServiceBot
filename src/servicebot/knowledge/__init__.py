"""RAG 知识层 —— 语料与检索。

不在 __init__ 里导入 retriever：它依赖 numpy/jieba，
按需 `from servicebot.knowledge import retriever` 触发加载即可。
"""
