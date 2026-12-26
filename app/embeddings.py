"""向量化：hashing embedding（词袋哈希），不是模型。

为什么不用真模型：要保证 clone 下来零依赖能跑。
生产环境换成 bge-m3，只要实现 embed_documents / embed_query 两个方法即可。
"""
from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """中文按单字切，再加相邻双字（bigram），缓解单字歧义。"""
    units = TOKEN_RE.findall((text or "").lower())
    tokens: list[str] = []
    for i, unit in enumerate(units):
        tokens.append(unit)
        if i + 1 < len(units) and len(unit) == 1 and len(units[i + 1]) == 1:
            tokens.append(unit + units[i + 1])
    return tokens


class HashingEmbeddings(Embeddings):
    """把文本哈希到固定维度，纯本地、无网络、结果可复现。"""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        counts: dict[int, float] = {}
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % self.dim
            counts[index] = counts.get(index, 0.0) + 1.0
        for index, count in counts.items():
            # sublinear tf：出现越多边际收益越小
            vector[index] = 1.0 + math.log(count)
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
