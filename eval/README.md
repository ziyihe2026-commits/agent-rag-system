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
      "document_id": "demo_doc_001",
      "chunk_indices": [12, 13, 14],
      "required_artifact_types": ["table"]
    }
  }
]
```

- `query`：用户问题。
- `gold.document_id`：标准答案所在文档。
- `gold.chunk_indices`：相关 chunk 在文档内的下标，可多个。
- `gold.required_artifact_types`：可选，要求命中的结构化类型（`table` / `image_ocr` / `formula` / `code`）。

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

### 如何建立可对外引用的评测集

1. 先确定语料：上传 5–20 篇真实技术文档，记录每篇的 `document_id`。
2. 从文档里挑 50–100 个问题，覆盖单跳、多跳、表格、代码、公式、无答案六类。
3. 对每个问题标注 `chunk_indices`；至少两人独立标注，冲突处讨论定稿。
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
pytest -q tests/test_fusion.py
```

CI 配置见 `.github/workflows/ci.yml`，每次 push / PR 自动执行语法检查与融合逻辑单测。
