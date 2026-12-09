# 评测说明

本目录提供两类评测脚本，均可在不启动完整多 Agent 服务的情况下单独运行。

## 1. 检索质量评测（retrieval_eval.py）

衡量「该找的 chunk 有没有被找回来」，输出 Recall@K、Precision@K、NDCG@K、MRR，
并附带引用质量（citation）与结构化证据（table / image_ocr / formula）诊断。

### 数据集格式

```json
[
  {
    "id": "q1",
    "query": "报告中对行业景气度的主要结论是什么？",
    "gold": {
      "document_name": "rag_basics.md",
      "anchors": ["RAG 先检索外部知识"],
      "required_artifact_types": ["table"]
    },
    "reference_answer": "可选，人工参考答案"
  }
]
```

- `query`：用户问题。
- `gold.document_id` 或 `gold.document_name`：二选一。`document_name` 会通过 MongoDB 的文档标题或文件名解析成文档 ID，避免硬编码 ObjectId。
- `gold.anchors`：推荐。黄金证据里的关键句，按子串匹配检索结果的 chunk 文本，与分块策略无关，重新分块后无需重标。
- `gold.chunk_indices`：兼容旧数据，依赖当前分块结果，重新分块后会失效。
- `gold.required_artifact_types`：可选，要求命中的结构化类型（`table` / `image_ocr` / `formula` / `code`）。
- `reference_answer`：可选，人工参考答案。不要写成 `answer`，否则会被当作生成答案参与引用质量诊断。

仓库自带两个示例文件，仅用于验证脚本可运行：

- `retrieval_dataset.example.json`
- `retrieval_dataset.demo.json`

### 运行

```bash
RETRIEVAL_DATASET=eval/retrieval_dataset.example.json python eval/retrieval_eval.py
```

可选环境变量：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `RETRIEVAL_DATASET` | `eval/retrieval_dataset.example.json` | 数据集路径 |
| `RETRIEVAL_COLLECTION` | `default_knowledge` | Qdrant collection |
| `RETRIEVAL_KS` | `5,10,20` | 要统计的 K 值 |
| `RETRIEVAL_PREFETCH_K` | `200` | 候选池大小 |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.7` | 检索分数阈值 |
| `RETRIEVAL_EVAL_OUT` | `eval/retrieval_results.json` | JSON 输出路径 |
| `RETRIEVAL_EVAL_MD_OUT` | 同名的 `.md` | Markdown 报告路径 |

### 内置黄金集（eval/golden_set/）

- `corpus/`：8 篇 Markdown 语料，覆盖 RAG 基础、检索指标、分块、向量与 BM25、融合重排、降级监控、多智能体、工程交付。
- `golden_set.json`：50 条问题，每条标注 `document_name` 和逐字锚点，包含 2 条多跳问题。
- `validate_golden_set.py`：校验 ID 唯一、文档存在、锚点逐字命中、分类覆盖和条目数量。

这份语料是仓库自带的演示数据，用来跑通“标注 → 检索 → 指标”的完整链路，不等同于真实业务文档；当前为单人标注，对外引用前应按下一节流程做双人复核。

先把 `corpus/` 里的文件按原文件名上传到知识库，然后运行：

```bash
python eval/golden_set/validate_golden_set.py
RETRIEVAL_DATASET=eval/golden_set/golden_set.json python eval/retrieval_eval.py
```

如果文档还没入库，对应条目会进入输出的 `skipped` 列表，并标出 `document_not_found` 或 `missing_gold_evidence`，不会被静默算成 0 分。因为用锚点而不是 `chunk_indices`，调整分块参数后不需要重新标注；语料本身被改动时，校验脚本会直接指出哪个锚点失效。

### 如何建立可对外引用的评测集

1. 先确定语料：上传 5–20 篇真实技术文档，记录每篇的 `document_id` 或文件名。
2. 从文档里挑 50–100 个问题，覆盖单跳、多跳、表格、代码、公式、无答案六类。
3. 对每个问题标注黄金证据：优先用 `document_name` + `anchors` 摘录原句，兼容旧数据时才用 `chunk_indices`；至少两人独立标注，冲突处讨论定稿。
4. 用同一份数据集跑优化前后两个版本，记录 Recall@K / MRR / NDCG 与延迟。
5. 数据集和结果一起提交到仓库，指标才可复现。

## 2. 回答质量评测（evaluate.py）

使用 LLM-as-a-Judge 对「生成回答 vs 参考答案」打 0–1 分，适合做版本间趋势对比。

### 数据集格式

```json
[
  {
    "question": "什么是 RAG?",
    "answer": "RAG 是检索增强生成……"
  }
]
```

运行：

```bash
python eval/evaluate.py
```

结果写入 `eval/results.json`。

注意：当前为单点评分，没有 rubric、没有人工校准，不能当作绝对准确率；
对外引用前应抽取 30–50 条做人工双标，Judge 与人工一致率 ≥85% 再采信。

## 3. 单元测试

```bash
pip install pytest
pytest -q tests/test_fusion.py tests/test_gold_matching.py
```

黄金集本身也可以先离线校验，不需要启动 Qdrant 和 MongoDB：

```bash
python eval/golden_set/validate_golden_set.py
python -m compileall -q eval
```

CI 配置见 `.github/workflows/ci.yml`，每次 push / PR 自动执行语法检查与融合逻辑单测。
