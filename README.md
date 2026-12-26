# Mini KB · 带权限和溯源的知识库问答

上传文档 → 按角色权限检索 → LLM 重排 → 生成带引用的答案。

- 后端：FastAPI
- 编排：LangChain（Chroma + RecursiveCharacterTextSplitter）
- 向量库：Chroma（本地持久化）
- 向量化：hashing embedding（可替换，见下）
- 重排：LLM 打分（可替换成 cross-encoder）
- 存储：SQLite 存文档元数据 + Chroma 存切片

---

## 快速开始

环境要求：Python 3.11+，并准备一个 DeepSeek API Key。

```bash
# 1. 创建并激活虚拟环境（Windows）
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux 用：
# python3 -m venv .venv
# source .venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
copy .env.example .env      # macOS / Linux: cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY

# 4. 启动
uvicorn app.main:app --reload --port 8010
```

Windows 也可以直接双击 `启动.bat`。它会依次尝试项目内 `.venv`、上级目录的 `.venv`，最后退回 PATH 里的 `python`。

打开 <http://127.0.0.1:8010>，页面上可以直接提问；接口文档在 <http://127.0.0.1:8010/docs>。

> ⚠️ 报 `No module named 'langchain_core'` 通常是解释器没用虚拟环境里的那个。确认启动命令使用的是 `.venv` 下的 Python。

---

## 角色与可见范围

角色通过请求头 `X-Role` 传递：`public | finance | hr | admin`，默认 `public`。

- 文档的 `visible_to` 取值：`public` / `finance` / `hr`；只有 `admin` 能发布非 `public` 的文档。
- 非 `admin` 只能检索和列出 `public` 与自己角色的文档；`admin` 不受限制。
- `X-Role` 是演示用的明文请求头，没有真正的鉴权。

---

## 接口

| 方法 | 路径 | 说明 | 需要角色 |
|---|---|---|---|
| POST | `/api/documents` | 新增文档（JSON） | public 及以上 |
| POST | `/api/documents/upload` | 上传 .txt / .md | public 及以上；非 public 仅 admin |
| GET | `/api/documents` | 文档列表（按角色过滤） | 任意 |
| DELETE | `/api/documents/{id}` | 删除 | **admin** |
| POST | `/api/ask` | 问答（检索 + 重排 + 引用） | 任意 |
| GET | `/api/health` | 健康检查 | 任意 |

---

## 三个核心设计

### 1. 权限在检索层过滤，不是查回来再筛

```python
# app/auth.py
def chroma_filter(role):
    scopes = visible_scopes(role)          # admin -> []（不过滤）；其他 -> [role, "public"]
    if not scopes:
        return None                        # 不过滤
    return {"visible_to": {"$in": scopes}}
```

```python
# app/rag.py
raw = self.store.similarity_search_with_score(query, k=k, filter=where)
```

**为什么不在查到之后筛**：先取 6 条、再筛掉 5 条，只剩 1 条，召回严重不足。
**在库里过滤，返回的 top-k 全是"你有权限看的"。**

### 2. Reranker 用 LLM 打分，不装模型

```python
# app/llm.py
async def rerank(llm, query, hits, top_n):
    prompt = 给每个候选打 0-10 分，只输出 JSON 数组
    按分数排序，取前 top_n
```

一次调用搞定所有候选，不用装 `sentence-transformers`（省 2GB torch）。
生产环境换成 `bge-reranker-base`（cross-encoder），只要换这个函数即可。

### 3. 引用溯源靠编号

```python
context = "[1] 《报销制度》第 3 段\n……\n[2] 《出差规定》第 1 段\n……"
# system: 用 [1][2] 标注引用
```

接口返回 `citations` 数组，前端能显示"这句话来自哪个文档第几段"。

---

## 已知局限

1. **向量化是 hashing 词袋，不是语义模型**。只能词面匹配，同义词检索不到。换 bge-m3 只需实现 `Embeddings` 的两个方法。
2. **重排是 LLM 打分，不是 cross-encoder**。准但慢（一次多 1 秒左右），候选多了成本会上升。
3. **权限是单角色**，没有"同一用户多角色"和"文档级 ACL"。
4. **没有分页**，文档多了列表会很长。
5. **没有鉴权**，`X-Role` 是明文头——真实系统要换成 JWT。
6. **没有自动化测试**，目前靠手动调用接口和页面验证。

---

## 目录

```
mini-kb/
  app/
    config.py      配置
    embeddings.py  hashing 向量化
    auth.py        角色 → 过滤条件
    store.py       SQLite 元数据
    rag.py         切片 / 入库 / 检索
    llm.py         模型 + 重排 + 生成
    main.py        FastAPI 接口 + 极简网页
  annotated/       带逐行注释的学习版代码与代码关联图（不参与运行）
  data/            SQLite + Chroma（运行时自动创建，已 gitignore）
  requirements.txt
  .env.example
```

---

## License

[MIT](LICENSE)
