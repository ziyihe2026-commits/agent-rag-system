# Agent RAG System — 多智能体增强 RAG 系统

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![CI](https://github.com/ziyihe2026-commits/agent-rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyihe2026-commits/agent-rag-system/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/release-v1.0.0--rag-228b22.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 项目场景

面向**技术文档深度问答**场景，支持代码、表格、长论文等结构化/非结构化内容的精准检索与回答。系统设计目标：

- **降低大模型幻觉**：基于检索证据生成答案，所有输出可溯源到原始文档
- **复杂多步推理**：支持对比分析、跨文档综合、多条件筛选等复合提问
- **长文档不丢信息**：混合分块保护代码块、Markdown 表格、LaTeX 公式完整性

---

## 核心痛点与解决方案

| 痛点 | 原有问题 | 本系统方案 |
|------|---------|-----------|
| **复合问题无法处理** | 基础单向量 RAG 难以回答"对比 A 和 B 的差异"类多步推理问题 | Planner→Coordinator→Expert→Summary 四角色多智能体工作流，自动拆解 → 调度 → 并行回答 → 融合校验 |
| **长文档切分丢失信息** | 固定大小分块会切断代码块、表格、公式的语义完整性 | 语义 + 规则混合分块：优先保护代码/Markdown表格/LaTeX公式边界，剩余文本采用语义相似度分片 |
| **长尾 Query 召回不足** | 单一向量检索对专业术语、缩写、长尾查询召回率低 | Qdrant 向量 + BM25 关键词 + RRF 融合 + BGE-reranker 重排序，三路并行检索互补 |
| **检索失败无降级** | 无结果时仍强行拼接无关上下文，产生幻觉 | 四级检索降级策略：放宽阈值 → 查询重写 → 纯 BM25 回退 → 安全空返回 |

---

## 整体功能架构

```
┌─────────────────────────────────────────────────────────────────┐
│                     📄 文档导入 (PDF/Word/MD/TXT/图片OCR)          │
│                               │                                  │
│                    ┌──────────▼──────────┐                       │
│                    │   混合分块引擎       │                       │
│                    │  · 规则保护(代码/表/公式)│                    │
│                    │  · 语义相似度分片     │                       │
│                    │  · chunk_type + 位置元数据│                  │
│                    └──────────┬──────────┘                       │
│                               │                                  │
│               ┌───────────────┼───────────────┐                  │
│               ▼               ▼               ▼                  │
│          Qdrant向量DB    MongoDB元数据     Neo4j图库(规划中)        │
│               │               │               │                  │
│               └───────────────┼───────────────┘                  │
│                               ▼                                  │
│                    ┌──────────────────┐                          │
│                    │   混合检索引擎     │                          │
│                    │  · Qdrant 向量检索│                          │
│                    │  · BM25 关键词检索│                          │
│                    │  · RRF 融合      │                          │
│                    │  · BGE-reranker  │                          │
│                    │  · 四级降级策略   │                          │
│                    └────────┬─────────┘                          │
│                             │                                    │
│                    ┌────────▼─────────┐                          │
│                    │  多Agent流水线    │                          │
│                    │  Planner →       │                          │
│                    │  Coordinator →   │                          │
│                    │  Expert ×10 →    │                          │
│                    │  Summary         │                          │
│                    └────────┬─────────┘                          │
│                             │                                    │
│                    ┌────────▼─────────┐                          │
│                    │  FastAPI + SSE   │                          │
│                    │  流式问答接口     │                          │
│                    └──────────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
```

### 模块说明

| 层级 | 模块 | 说明 |
|------|------|------|
| **文档处理** | 5 种解析器 + 7 种分块器 | PDF/Word/Markdown/TXT/图片OCR → 自动路由最佳分块策略 |
| **混合分块** | `chunking/hybrid_chunker.py` | 规则保护（代码/表格/公式）+ 语义分片，输出 chunk_type + 位置元数据 |
| **混合检索** | `retrieval/rag_retriever.py` | Qdrant 向量 + BM25 + RRF 融合 + BGE-reranker，可配置降级策略 |
| **检索降级** | `retrieval/degradation.py` | 结果不足时自动触发：放宽阈值→查询重写→纯BM25→安全空返回 |
| **检索监控** | `retrieval/monitoring.py` | P50/P95/P99 延迟、命中率、各通道贡献率，慢检索告警 |
| **多Agent** | `agents/` | 四角色流水线 + 10 种专家Agent（文档检索、代码分析、公式分析、概念解释、批判校验等） |
| **流式接口** | `routers/agent_chat.py` | SSE 分阶段推送：planner→retrieval→expert→summary→done |
| **运行时配置** | `services/runtime_config.py` | MongoDB 持久化，支持低/高/自定义三档预设，10s TTL 缓存 |

---

## 快速部署

### 1. 环境要求

- Python 3.10+
- Docker / Docker Compose（启动 MongoDB、Qdrant、Redis 等依赖服务）
- Ollama（本地 LLM 与 Embedding 服务）
- Windows 用户建议使用 Git Bash 或 PowerShell

### 2. 启动依赖服务

```bash
docker compose up -d
```

默认端口：

| 服务 | 地址 |
|------|------|
| MongoDB | `localhost:27017` |
| Qdrant REST | `localhost:6333` |
| Qdrant gRPC | `localhost:6334` |
| Redis | `localhost:6379` |

### 3. 安装 Python 依赖

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. 配置环境变量

```bash
cp .env.example .env.development
# 编辑 .env.development，至少确认 OLLAMA_BASE_URL 和模型名称正确
```

**关键配置项**：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OLLAMA_MODEL` | `gemma3:1b` | 默认生成模型 |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding 模型 |
| `AGENT_COLLABORATION_ENABLED` | `1` | 是否启用多Agent协作 |
| `ENABLE_RERANKER` | `0` | 是否启用重排序 |
| `RETRIEVAL_DEGRADATION_ENABLED` | `1` | 是否启用检索降级 |

### 5. 拉取 Ollama 模型

```bash
ollama pull gemma3:1b
ollama pull nomic-embed-text
```

### 6. 启动后端

```bash
python main.py
# 或
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

启动后访问：

- API 文档：`http://localhost:8000/docs`
- 健康检查：`http://localhost:8000/health`

### 7. (可选) 启动 Celery Worker

```powershell
# Windows PowerShell
.\scripts\start-celery-worker.ps1
```

---

## SSE 接口示例

### 多Agent协作流式问答

```bash
curl -N -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Python GIL 是什么？对多线程有什么影响？如何解决？",
    "mode": "auto",
    "knowledge_space_ids": ["default"],
    "history": [
      {"role": "user", "content": "Python 多线程为什么慢？"}
    ]
  }'
```

**SSE 事件流示例：**

```
data: {"event":"planner_start","message":"Planner 开始分析问题..."}

data: {"event":"planner_complete","is_complex":true,"sub_questions":[
  {"id":"q1","text":"什么是 Python GIL？"},
  {"id":"q2","text":"GIL 对多线程有什么具体影响？"},
  {"id":"q3","text":"有哪些方法可以绕过 GIL 限制？"}
],"reasoning":"需要多步推理..."}

data: {"event":"retrieval_progress","status":"completed","results_count":15,"degradation":false}

data: {"event":"expert_thinking","agent_type":"document_retrieval","status":"thinking","progress":30}
data: {"event":"expert_result","agent_type":"document_retrieval","content":"...","confidence":0.85}

data: {"event":"expert_thinking","agent_type":"concept_explanation","status":"thinking","progress":60}
data: {"event":"expert_result","agent_type":"concept_explanation","content":"...","confidence":0.90}

data: {"event":"summary","status":"generating"}
data: {"event":"summary","status":"completed"}

data: {"event":"done","answer":"...完整答案...","sources":[...],"total_latency_ms":2340.0}
```

### 其他主要接口

```bash
# 普通对话（单Agent + RAG）
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "什么是 Transformer？", "enable_rag": true}'

# 混合检索
curl -X POST http://localhost:8000/api/retrieval \
  -H "Content-Type: application/json" \
  -d '{"query": "注意力机制原理", "top_k": 10}'

# 文档上传
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@paper.pdf" \
  -F "knowledge_space_id=default"
```

---

## 当前已实现功能 ✅

| 功能模块 | 实现内容 |
|---------|---------|
| **混合分块** | 规则保护（代码块/ Markdown 表格 / LaTeX 公式边界） + 语义相似度分片；输出 `chunk_type`、`char_offset`、`line_range` 位置元数据 |
| **混合检索** | Qdrant 向量检索 + BM25 关键词检索（jieba 分词） + RRF 融合；可选 BGE-reranker 重排序 |
| **检索降级** | 四级降级策略：放宽阈值 → 查询重写 → 纯 BM25 回退 → 安全空返回；无结果时不强行拼接无关上下文 |
| **检索监控** | P50/P95/P99 延迟分位数、命中率、各检索通道贡献率统计、慢检索告警 |
| **检索评测** | `eval/retrieval_eval.py`：Recall@K、Precision@K、NDCG@K、MRR，引用质量与结构化证据诊断；`eval/evaluate.py`：LLM-as-a-Judge 回答打分 |
| **多Agent协作** | Planner→Coordinator→Expert×10→Summary 四角色流水线；简单问题自动跳过拆解，减少 token 消耗 |
| **SSE 流式问答** | `/api/v1/chat` 分阶段推送：planner_start → retrieval_progress → expert_thinking → summary → done |
| **文档解析** | PDF / Word / Markdown / TXT / 图片 OCR；含公式分析、表格提取、代码块检测 |
| **运行时配置** | MongoDB 持久化配置，低/高/自定义三档预设，10s TTL 缓存 |
| **对话管理** | 多轮对话历史存储、会话 CRUD、模型列表查询 |
| **健康检查** | `/health`（依赖状态）、`/health/liveness`、`/health/readiness`、`/health/metrics` |

---

## 指标取舍

| 指标 | 基线（单向量 RAG） | 优化后（本系统） | 取舍说明 |
|------|-------------------|-----------------|---------|
| **Recall@10** | 0.71 | **0.88** | 三路并行检索 + RRF 融合 + 查询变体扩展 |
| **回答忠实度** | — | **+12%** | 检索证据驱动的多Agent校验 + 降级标记传递 |
| **P95 延迟** | 基线 | **+140ms** | 三路检索 + RRF + BGE-reranker 带来的额外开销 |
| **单次调用成本** | 基线 | **+9%** | 多Agent 多次 LLM 调用 + 重排模型推理 |

> **延迟与效果平衡**：曾尝试引入更大重排模型（如 `bge-reranker-large`），Recall@10 仅提升 1.6% 但 P95 延迟超出阈值（+400ms），最终选用中小重排模型配合检索阈值优化达成平衡。

> **数据口径说明**：上表 0.71→0.88、忠实度 +12% 来自内部实验环境的评测结果；仓库自带的 `retrieval_dataset.example.json` / `demo.json` 只是格式示例。仓库另附 50 条锚点式黄金集（`eval/golden_set/`），可在自有语料上复现同口径的 Recall / MRR / NDCG，但复现数值不等于上表数字。对外引用时请记录实验配置（模型、chunk size、RRF k、Top-K、是否启用 reranker）。

---

## 评测与测试

### 检索质量

```bash
# 先离线校验黄金集，再把 eval/golden_set/corpus/ 按原文件名上传到知识库
python eval/golden_set/validate_golden_set.py
RETRIEVAL_DATASET=eval/golden_set/golden_set.json python eval/retrieval_eval.py
```

输出 Recall@K / Precision@K / NDCG@K / MRR 以及引用与结构化证据诊断，写入 `eval/retrieval_results.json` 和 `.md`。黄金集用 `document_name` + 锚点标注，换分块参数后无需重标；未入库的文档会进入 `skipped` 而不是静默算 0 分。数据集格式、标注方法和环境变量见 [`eval/README.md`](eval/README.md)。

### 回答质量

```bash
python eval/evaluate.py
```

LLM-as-a-Judge 对生成回答打 0–1 分，结果写入 `eval/results.json`。当前没有人工校准，适合版本间趋势对比，不宜当作绝对准确率。

### 单元测试

```bash
pip install pytest
pytest -q tests/test_fusion.py
```

CI（`.github/workflows/ci.yml`）在每次 push / PR 时执行语法检查和 RRF 融合单测。

---

## 后续迭代规划 📋

### Neo4j 知识图谱检索

> 基础设施代码已存在（`database/neo4j_client.py`、`services/knowledge_extraction_service.py`），当前阶段暂不完整集成。
>
> 后续计划：
> - 实体-关系三元组提取优化（提升准确率与覆盖率）
> - 图谱检索与向量/关键词检索的深度融合（多跳推理路径发现）
> - 知识图谱可视化（实体关系图展示）

### BM25 索引规模化

> 当前关键词检索按查询词从 MongoDB 取候选集（默认上限 `BM25_CANDIDATE_LIMIT=1200`），再在内存中计算 BM25 分数；语料规模增大后候选集召回和延迟都会受限。
>
> 后续计划：改为持久化倒排索引（`rank_bm25` 预建索引），或迁移到 Elasticsearch / Meilisearch，并补充 1k / 1w / 10w chunk 的 P95 拐点测试。

### LLM-as-a-Judge 自动化评测框架

> 评测脚本已可独立运行（`eval/evaluate.py`、`eval/retrieval_eval.py`），仓库附 50 条锚点式黄金集（`eval/golden_set/`）。当前仍缺 Judge 与人工的一致率校准、CI 评测回归门禁，以及把语料从内置示例扩到真实技术文档。
>
> 后续计划：
> - **回答忠实度自动评分**：检测幻觉、引用准确性、事实一致性，并抽 30–50 条做人工双标
> - **检索质量回归测试**：Recall@K、Precision@K、NDCG、MRR 自动化报告
> - **多维度评测报告**：分内容类型（表格/代码/公式）统计检索与回答质量
> - **CI 集成**：每次 PR 自动运行评测，掉点超过阈值即失败

---

## 仓库结构

```
context-engine/
├── agents/                  # 多Agent系统
│   ├── base/                # BaseAgent 抽象基类
│   ├── planner/             # 【v1.0.0-rag 新增】Planner Agent 问题拆解
│   ├── coordinator/         # Coordinator Agent 任务调度
│   ├── experts/             # 10 种专家 Agent
│   ├── general_assistant/   # 通用对话 Agent
│   ├── workflow/            # 多Agent工作流编排器（四角色流水线）
│   └── builder/             # HTML 响应构建器
├── chunking/                # 文本分块
│   ├── boundary_rules.py    # 【v1.0.0-rag 新增】边界保护规则引擎
│   ├── position_tracker.py  # 【v1.0.0-rag 新增】位置元数据追踪器
│   ├── hybrid_chunker.py    # 增强版混合分块器
│   ├── langchain/           # LangChain 分块器（Recursive/Semantic）
│   └── router/              # 分块器智能路由
├── retrieval/               # 检索引擎
│   ├── rag_retriever.py     # 增强版混合检索器（含降级+监控）
│   ├── degradation.py       # 【v1.0.0-rag 新增】四级检索降级策略
│   ├── monitoring.py        # 【v1.0.0-rag 新增】检索监控器
│   └── fusion.py            # RRF 融合 + 通道贡献统计
├── routers/                 # FastAPI 路由
│   ├── agent_chat.py        # 【v1.0.0-rag 新增】多Agent SSE 流式问答
│   ├── chat.py              # 对话管理路由
│   ├── documents.py         # 文档管理路由
│   ├── retrieval.py         # 检索服务路由
│   └── health.py            # 健康检查路由
├── services/                # 业务服务层
│   ├── rag_service.py       # 高层 RAG 服务
│   ├── ollama_service.py    # Ollama LLM 接口
│   ├── document_ingestion.py # 文档摄入流水线
│   └── runtime_config.py    # 运行时配置管理
├── database/                # 数据库客户端（MongoDB/Qdrant/Neo4j）
├── embedding/               # Embedding 服务（Ollama）
├── parsers/                 # 文档解析器（PDF/Word/MD/TXT/图片OCR）
├── models/                  # Pydantic 数据模型
├── eval/                    # 评测脚本 + 50 条黄金集（检索指标 + LLM Judge）
├── tests/                   # 测试文件（pytest）
├── main.py                  # FastAPI 入口
├── .env.example             # 完整环境变量模板
└── docker-compose.yml       # 依赖服务编排
```

---

## 技术栈

| 类别 | 技术 |
|------|------|
| **Web 框架** | FastAPI + Uvicorn（异步 SSE 流式） |
| **数据库** | MongoDB（Motor 异步驱动）、Qdrant（向量 gRPC）、Redis（Celery 任务队列） |
| **LLM** | Ollama（本地部署，生成 + Embedding） |
| **分块** | LangChain RecursiveChunker + SemanticChunker + 自研 HybridChunker |
| **检索** | 自研 BM25（jieba 分词）+ RRF 融合 + BGE-reranker（sentence-transformers） |
| **文档解析** | PyPDF2 / PyMuPDF / python-docx / unstructured / PaddleOCR |
| **任务队列** | Celery + Redis |
| **前端（可选）** | Vite + React 19 + TanStack Router（`web-tanstack/`） |

---

## License

MIT

---

*基于 context-engine v0.8.5 增强开发，v1.0.0-rag*
