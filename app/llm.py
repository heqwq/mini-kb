"""模型客户端 + 两个 prompt：重排（rerank）、生成答案。"""
from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from . import config


def build_llm() -> ChatOpenAI | None:
    """没配 key 就返回 None，接口层会给出明确提示。"""
    if not config.API_KEY:
        return None
    return ChatOpenAI(
        model=config.MODEL,
        api_key=config.API_KEY,
        base_url=config.API_BASE,
        temperature=0.0,
        timeout=60,
        max_retries=2,
    )


# --------------------------------------------------------------------------- #
# 重排：让模型给每个候选打分，按分排序
# --------------------------------------------------------------------------- #
RERANK_SYSTEM = "你是检索重排器，只输出 JSON 数组，不要解释。"
RERANK_USER = """问题：{query}

候选段落：
{candidates}

给每个候选打 0-10 的相关度分（不相关给 0），只输出 JSON 数组，如 [8, 3, 0, 5]，顺序与候选一致。"""


def _parse_scores(text: str, n: int) -> list[float] | None:
    match = re.search(r"\[[^\]]*\]", text)
    if not match:
        return None
    try:
        arr = json.loads(match.group(0))
        if len(arr) != n:
            return None
        return [float(x) for x in arr]
    except (ValueError, TypeError):
        return None


async def rerank(llm: ChatOpenAI, query: str, hits: list[dict], top_n: int) -> list[dict]:
    """LLM 重排。失败就退回向量顺序，保证接口不挂。"""
    if not hits:
        return []
    lines = "\n".join(f"[{i + 1}] {h['text'][:200]}" for i, h in enumerate(hits))
    prompt = RERANK_USER.format(query=query, candidates=lines)
    scores: list[float] | None = None
    try:
        resp = await llm.ainvoke([SystemMessage(RERANK_SYSTEM), HumanMessage(prompt)])
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        scores = _parse_scores(text, len(hits))
    except Exception:  # noqa: BLE001 模型调用失败不该让整个请求挂掉
        scores = None

    if scores is None:
        for h in hits:
            h["rerank_score"] = None
        return hits[:top_n]

    for h, s in zip(hits, scores):
        h["rerank_score"] = s
    hits.sort(key=lambda h: (-(h["rerank_score"] or 0.0), -h["score"]))
    return hits[:top_n]


# --------------------------------------------------------------------------- #
# 生成：带引用的回答
# --------------------------------------------------------------------------- #
ANSWER_SYSTEM = (
    "你是知识库助手。只根据给定资料回答，"
    "引用时用 [1][2] 标注来源编号；"
    "资料里没有的信息直接说「资料中没有提到」，不要编造。"
)
ANSWER_USER = """资料：
{context}

问题：{query}"""


async def answer(llm: ChatOpenAI, query: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] 《{h['title']}》第 {h['chunk'] + 1} 段\n{h['text']}" for i, h in enumerate(hits)
    )
    messages = [SystemMessage(ANSWER_SYSTEM), HumanMessage(ANSWER_USER.format(context=context, query=query))]
    resp = await llm.ainvoke(messages)
    return resp.content if isinstance(resp.content, str) else str(resp.content)
