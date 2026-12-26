# ┌────────────────────────────────────────────────────────────────────┐
# │ embeddings.py —— 文本 → 512 维向量（hashing，不是模型）             │
# │ 谁调用我：Chroma 内部回调（embed_documents / embed_query）          │
# │ 我调用谁：无                                                       │
# │ 改这里会影响：向量维度、检索质量。改维度必须清空 data/chroma        │
# └────────────────────────────────────────────────────────────────────┘
"""向量化：hashing embedding（词袋哈希），不是模型。"""            # 文件说明：这段代码把文本变成数字，但不是神经网络
from __future__ import annotations                                  # 延迟类型注解

import hashlib                                                      # 用来算 MD5（把词映射成数字）
import math                                                         # 用 log 和开方
import re                                                          # 正则，用来切词

from langchain_core.embeddings import Embeddings                    # LangChain 定的接口，实现它才能塞给 Chroma

TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")                # 正则：连续的英文数字 或 单个汉字


def tokenize(text: str) -> list[str]:                               # 定义函数：把一句话切成词
    """中文按单字切，再加相邻双字（bigram），缓解单字歧义。"""
    units = TOKEN_RE.findall((text or "").lower())                   # 转小写后按正则找出所有词元
    tokens: list[str] = []                                          # 准备一个空列表装结果
    for i, unit in enumerate(units):                                # 逐个遍历，同时拿到索引 i
        tokens.append(unit)                                         # 先把这个词本身放进去
        if i + 1 < len(units) and len(unit) == 1 and len(units[i + 1]) == 1:   # 如果当前和下一个都是单个汉字
            tokens.append(unit + units[i + 1])                      # 把两个字拼起来也放进去（如「金额」「额为」）
    return tokens                                                   # 返回词列表


class HashingEmbeddings(Embeddings):                                # 继承 LangChain 的 Embeddings 抽象类
    """把文本哈希到固定维度，纯本地、无网络、结果可复现。"""

    def __init__(self, dim: int = 512) -> None:                     # 构造函数：默认 512 维
        self.dim = dim                                              # 存起来，后面要用

    def _embed(self, text: str) -> list[float]:                     # 核心函数：一段文本 → 512 个数
        vector = [0.0] * self.dim                                   # 先造 512 个 0，代表 512 个空桶
        counts: dict[int, float] = {}                               # 字典：桶编号 → 这个桶落进了几个词
        for token in tokenize(text):                                # 把文本切成词，逐个处理
            digest = hashlib.md5(token.encode("utf-8")).hexdigest() # 算这个词的 MD5（一串 32 位十六进制）
            index = int(digest[:8], 16) % self.dim                  # 取前 8 位转成整数，对 512 取余 → 得到桶编号
            counts[index] = counts.get(index, 0.0) + 1.0            # 这个桶计数 +1
        for index, count in counts.items():                         # 遍历有词的桶
            # sublinear tf：出现越多边际收益越小
            vector[index] = 1.0 + math.log(count)                   # 出现 1 次记 1 分，10 次记 3.3 分（不是 10 分）
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0         # 算向量长度（L2 范数）；0 长度兜底成 1 防止除零
        return [v / norm for v in vector]                           # 每个数除以长度 → 向量长度变成 1

    def embed_documents(self, texts: list[str]) -> list[list[float]]:   # Chroma 要求实现的方法：批量把文档变向量
        return [self._embed(t) for t in texts]                      # 逐个调用 _embed

    def embed_query(self, text: str) -> list[float]:                # Chroma 要求实现的方法：把「问题」变向量
        return self._embed(text)                                    # 用同一套算法，保证和文档在同一个空间
