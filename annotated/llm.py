# ┌────────────────────────────────────────────────────────────────────┐
# │ llm.py —— 模型客户端 + 重排 + 生成                                  │
# │ 谁调用我：main.py（lifespan 里 build_llm；ask 里 rerank / answer）  │
# │ 我调用谁：DeepSeek（通过 ChatOpenAI，OpenAI 协议）                  │
# │ 改这里会影响：答案质量、重排顺序、没配 key 时接口返回 503            │
# └────────────────────────────────────────────────────────────────────┘
"""模型客户端 + 两个 prompt：重排（rerank）、生成答案。"""          # 文件说明：这里管所有「跟大模型打交道」的事
from __future__ import annotations                                  # 延迟类型注解

import json                                                         # 解析模型返回的 JSON
import re                                                           # 从一堆文字里抓出 JSON 数组

from langchain_core.messages import HumanMessage, SystemMessage      # 两种消息：系统设定 / 用户输入
from langchain_openai import ChatOpenAI                             # 用 OpenAI 协议调 DeepSeek

from . import config                                                # 配置


def build_llm() -> ChatOpenAI | None:                               # 造模型客户端；没 key 返回 None
    """没配 key 就返回 None，接口层会给出明确提示。"""
    if not config.API_KEY:                                          # 如果没配 key
        return None                                                 # 返回 None，让上层处理（而不是启动就崩）
    return ChatOpenAI(                                              # 造客户端
        model=config.MODEL,                                         # 模型名
        api_key=config.API_KEY,                                     # 密钥
        base_url=config.API_BASE,                                   # ⭐ 改这里就能切到内网/别的模型
        temperature=0.0,                                            # ⭐ 0 = 输出尽量确定，评测才可复现
        timeout=60,                                                 # 60 秒超时
        max_retries=2,                                              # 失败重试 2 次
    )


# --------------------------------------------------------------------------- #
# 重排：让模型给每个候选打分，按分排序
# --------------------------------------------------------------------------- #
RERANK_SYSTEM = "你是检索重排器，只输出 JSON 数组，不要解释。"          # 系统设定：压住它，别写废话
RERANK_USER = """问题：{query}

候选段落：
{candidates}

给每个候选打 0-10 的相关度分（不相关给 0），只输出 JSON 数组，如 [8, 3, 0, 5]，顺序与候选一致。"""
# ↑ 用户提示模板：占位符 {query} {candidates} 后面会被替换


def _parse_scores(text: str, n: int) -> list[float] | None:         # 从模型输出里解析出分数数组
    match = re.search(r"\[[^\]]*\]", text)                          # 用正则找第一个 [ ... ]
    if not match:                                                   # 没找到
        return None                                                 # 返回 None（上层会降级）
    try:                                                            # 试着解析
        arr = json.loads(match.group(0))                            # 把 [8,3,0] 解析成列表
        if len(arr) != n:                                           # 数量对不上（模型多给少给）
            return None                                             # 也不认
        return [float(x) for x in arr]                              # 转成浮点数返回
    except (ValueError, TypeError):                                 # 解析失败
        return None                                                 # 返回 None


async def rerank(llm: ChatOpenAI, query: str, hits: list[dict], top_n: int) -> list[dict]:
    # ↑ 重排：输入问题 + 候选列表，返回排序后的前 top_n 个
    """LLM 重排。失败就退回向量顺序，保证接口不挂。"""
    if not hits:                                                    # 没有候选
        return []                                                   # 直接返回空
    lines = "\n".join(f"[{i + 1}] {h['text'][:200]}" for i, h in enumerate(hits))
    # ↑ 把每个候选拼成 "[1] 前200字"，再连成多行
    prompt = RERANK_USER.format(query=query, candidates=lines)       # 填进模板
    scores: list[float] | None = None                               # 先假设拿不到分数
    try:                                                            # 保护：模型调用可能失败
        resp = await llm.ainvoke([SystemMessage(RERANK_SYSTEM), HumanMessage(prompt)])   # 发请求
        text = resp.content if isinstance(resp.content, str) else str(resp.content)      # 取出文本内容
        scores = _parse_scores(text, len(hits))                     # 解析分数
    except Exception:  # noqa: BLE001 模型调用失败不该让整个请求挂掉
        scores = None                                               # 出任何错都当成「没拿到分数」

    if scores is None:                                              # ⭐ 降级路径：解析失败 / 调用失败
        for h in hits:                                              # 给每个候选
            h["rerank_score"] = None                                # 标记「没重排过」
        return hits[:top_n]                                         # 直接拿向量顺序的前 N 个

    for h, s in zip(hits, scores):                                  # 把分数挨个写回候选
        h["rerank_score"] = s
    hits.sort(key=lambda h: (-(h["rerank_score"] or 0.0), -h["score"]))   # 按分数降序；同分再看向量分
    return hits[:top_n]                                             # 取前 N 个


# --------------------------------------------------------------------------- #
# 生成：带引用的回答
# --------------------------------------------------------------------------- #
ANSWER_SYSTEM = (
    "你是知识库助手。只根据给定资料回答，"                          # ① 不许自由发挥
    "引用时用 [1][2] 标注来源编号；"                                 # ② 要求标引用
    "资料里没有的信息直接说「资料中没有提到」，不要编造。"              # ③ 允许说不知道
)
ANSWER_USER = """资料：
{context}

问题：{query}"""                                                   # 用户提示：资料 + 问题


async def answer(llm: ChatOpenAI, query: str, hits: list[dict]) -> str:   # 生成答案
    context = "\n\n".join(                                          # 把候选拼成上下文
        f"[{i + 1}] 《{h['title']}》第 {h['chunk'] + 1} 段\n{h['text']}" for i, h in enumerate(hits)
        # ↑ ⭐ 编号 + 标题 + 第几段 —— 这样模型才能写「根据 [1]」，用户也能溯源
    )
    messages = [SystemMessage(ANSWER_SYSTEM), HumanMessage(ANSWER_USER.format(context=context, query=query))]
    # ↑ 两条消息：系统规则 + 用户内容
    resp = await llm.ainvoke(messages)                              # 调模型
    return resp.content if isinstance(resp.content, str) else str(resp.content)   # 返回文本
