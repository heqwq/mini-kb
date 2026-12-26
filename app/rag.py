"""向量库：切片 → 入库 → 检索（带权限过滤）→ 重排。"""
from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .auth import chroma_filter
from .embeddings import HashingEmbeddings


class RagService:
    def __init__(self) -> None:
        """初始化 RAG 服务。

        构造文本向量化模型、Chroma 持久化向量库与递归文本切分器，
        作为后续切片入库、检索和重排的基础组件。

        Args:
            self: RagService 实例本身。

        Returns:
            None: 构造函数无返回值。
        """
        # 文本向量化模型（基于哈希，维度由配置决定）
        self.embeddings = HashingEmbeddings(config.EMBED_DIM)
        # Chroma 持久化向量库，集合名为 docs，使用上述向量化模型
        self.store = Chroma(
            collection_name="docs",
            embedding_function=self.embeddings,
            persist_directory=str(config.CHROMA_DIR),
        )
        # 递归切分：先按段落，再按行、句号、分号、逗号、空格
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "；", "，", " "],
        )

    def count(self) -> int:
        return len(self.store.get(include=[])["ids"])

    # ------------------------------------------------------------------ #
    def add_document(self, doc_id: str, title: str, content: str, visible_to: str) -> int:
        """切片入库。同 doc_id 的旧切片先删掉，保证重复上传不会堆重复块。"""
        self.delete_document(doc_id)
        chunks = self.splitter.split_text(content)
        if not chunks:
            return 0
        metadatas = [
            {"doc_id": doc_id, "title": title, "visible_to": visible_to, "chunk": i}
            for i in range(len(chunks))
        ]
        ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
        self.store.add_texts(texts=chunks, metadatas=metadatas, ids=ids)
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        ids = self.store.get(where={"doc_id": doc_id}, include=[])["ids"]
        if ids:
            self.store.delete(ids=ids)

    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, role: str, k: int | None = None) -> list[dict[str, Any]]:
        """检索。**权限过滤在向量库这一层完成**，不是查回来再筛。"""
        k = k or config.TOP_K
        where = chroma_filter(role)
        if where:
            raw = self.store.similarity_search_with_score(query, k=k, filter=where)
        else:
            raw = self.store.similarity_search_with_score(query, k=k)

        hits: list[dict[str, Any]] = []
        for doc, distance in raw:
            hits.append(
                {
                    "text": doc.page_content,
                    "title": doc.metadata.get("title", ""),
                    "doc_id": doc.metadata.get("doc_id", ""),
                    "chunk": int(doc.metadata.get("chunk", 0)),
                    "visible_to": doc.metadata.get("visible_to", ""),
                    # Chroma 返回的是「距离」，越小越像；转成 0~1 的相似度方便展示
                    "score": round(1.0 / (1.0 + max(float(distance), 0.0)), 4),
                }
            )
        return hits
