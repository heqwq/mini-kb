# ┌────────────────────────────────────────────────────────────────────┐
# │ rag.py —— 向量库：切片 / 入库 / 检索（带权限过滤）                  │
# │ 谁调用我：main.py（create_document / ask / delete_document）       │
# │ 我调用谁：embeddings.py（向量化）、auth.py（权限）、Chroma（存储）   │
# │ 改这里会影响：检索结果、引用内容、权限范围                          │
# └────────────────────────────────────────────────────────────────────┘
"""向量库：切片 → 入库 → 检索（带权限过滤）→ 重排。"""            # 文件说明：这文件管向量库，不管模型生成
from __future__ import annotations                                  # 延迟类型注解

from typing import Any                                              # Any = 任意类型，用于类型标注

from langchain_chroma import Chroma                                 # LangChain 对 Chroma 的封装
from langchain_text_splitters import RecursiveCharacterTextSplitter # 递归切片器

from . import config                                                # 配置（切片大小、维度、k 值）
from .auth import chroma_filter                                     # 角色 → 过滤条件的转换
from .embeddings import HashingEmbeddings                           # 我们自己写的向量化器


class RagService:                                                   # 一个类，把向量库的操作包起来
    def __init__(self) -> None:                                     # 构造函数：服务启动时执行一次
        self.embeddings = HashingEmbeddings(config.EMBED_DIM)       # 造一个向量化器（512 维）
        self.store = Chroma(                                        # 打开向量库
            collection_name="docs",                                 # 集合名，相当于「数据库里的表名」
            embedding_function=self.embeddings,                     # ⭐ 关键：把向量化器交给 Chroma，它自己调
            persist_directory=str(config.CHROMA_DIR),               # 持久化目录，重启数据还在
        )
        # 递归切分：先按段落，再按行、句号、分号、逗号、空格
        self.splitter = RecursiveCharacterTextSplitter(             # 造一个切片器
            chunk_size=config.CHUNK_SIZE,                           # 每块最多 300 字
            chunk_overlap=config.CHUNK_OVERLAP,                     # 相邻块重叠 40 字
            separators=["\n\n", "\n", "。", "；", "，", " "],       # 切分优先级：一级切不动就往下一级
        )

    def count(self) -> int:                                         # 数一数库里有多少个块
        return len(self.store.get(include=[])["ids"])               # get 只取 id、不取内容，快

    # ------------------------------------------------------------------ #
    def add_document(self, doc_id: str, title: str, content: str, visible_to: str) -> int:
        # ↑ 加一个文档：参数是 ID、标题、正文、谁可见；返回切成了几个块
        """切片入库。同 doc_id 的旧切片先删掉，保证重复上传不会堆重复块。"""
        self.delete_document(doc_id)                                # ⭐ 先删旧的 → 保证幂等（传 10 次结果一样）
        chunks = self.splitter.split_text(content)                  # 把正文切成块，得到一个字符串列表
        if not chunks:                                              # 如果切出来是空的（正文全是空白）
            return 0                                                # 什么都不存，返回 0
        metadatas = [                                               # 给每个块造一份「身份证」
            {"doc_id": doc_id, "title": title, "visible_to": visible_to, "chunk": i}
            # ↑ 哪个文档、什么标题、谁能看、第几块 —— 后面过滤和溯源都靠它
            for i in range(len(chunks))                             # 对每个块下标循环一次
        ]
        ids = [f"{doc_id}-{i}" for i in range(len(chunks))]         # 给每个块一个唯一 ID，如 abc123-0
        self.store.add_texts(texts=chunks, metadatas=metadatas, ids=ids)   # ⭐ 存进 Chroma（它内部自动调 embedding）
        return len(chunks)                                          # 返回存了几个块

    def delete_document(self, doc_id: str) -> None:                 # 删一个文档的所有块
        ids = self.store.get(where={"doc_id": doc_id}, include=[])["ids"]   # 先按 doc_id 查出所有块 ID
        if ids:                                                     # 如果查到了
            self.store.delete(ids=ids)                              # 按 ID 批量删除

    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, role: str, k: int | None = None) -> list[dict[str, Any]]:
        # ↑ 检索：问题 + 角色 → 返回候选列表
        """检索。**权限过滤在向量库这一层完成**，不是查回来再筛。"""
        k = k or config.TOP_K                                       # 没传 k 就用默认 8
        where = chroma_filter(role)                                 # 把角色翻译成过滤条件（admin 得到 None）
        if where:                                                   # 有过滤条件（普通角色）
            raw = self.store.similarity_search_with_score(query, k=k, filter=where)
            # ↑ ⭐ 在向量库里过滤 + 检索，一次完成
        else:                                                       # 没条件（admin）
            raw = self.store.similarity_search_with_score(query, k=k)   # 直接检索全部

        hits: list[dict[str, Any]] = []                             # 准备装结果的列表
        for doc, distance in raw:                                   # 每个结果是一个 (文档对象, 距离) 对
            hits.append(                                            # 转成我们要的字典
                {
                    "text": doc.page_content,                       # 块的内容
                    "title": doc.metadata.get("title", ""),         # 来源标题（用于引用）
                    "doc_id": doc.metadata.get("doc_id", ""),       # 来源文档 ID
                    "chunk": int(doc.metadata.get("chunk", 0)),      # 第几块
                    "visible_to": doc.metadata.get("visible_to", ""),    # 谁能看
                    # Chroma 返回的是「距离」，越小越像；转成 0~1 的相似度方便展示
                    "score": round(1.0 / (1.0 + max(float(distance), 0.0)), 4),   # 距离0→1.0，距离∞→0
                }
            )
        return hits                                                 # 返回候选列表（顺序还是向量顺序）
