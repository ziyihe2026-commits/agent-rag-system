"""校验黄金集：ID 唯一、文档存在、锚点逐字命中、字段完整。

用法：
    python eval/golden_set/validate_golden_set.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus"
DATASET_PATH = BASE_DIR / "golden_set.json"

REQUIRED_CATEGORIES = {"single_hop", "multi_hop", "process", "definition", "comparison", "boundary"}


def load_items() -> list[dict]:
    with DATASET_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("golden_set.json 顶层必须是数组")
    return data


def main() -> int:
    items = load_items()
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    doc_cache: dict[str, str] = {}
    category_counts: Counter[str] = Counter()
    per_doc_counts: Counter[str] = Counter()

    for index, item in enumerate(items):
        prefix = f"#{index + 1}"
        item_id = item.get("id")
        if not item_id:
            errors.append(f"{prefix} 缺少 id")
        elif item_id in seen_ids:
            errors.append(f"{prefix} id 重复：{item_id}")
        else:
            seen_ids.add(item_id)
            prefix = item_id

        query = item.get("query")
        if not isinstance(query, str) or not query.strip():
            errors.append(f"{prefix} query 为空")

        gold = item.get("gold") or {}
        doc_name = gold.get("document_name")
        anchors = gold.get("anchors") or []

        if not doc_name:
            errors.append(f"{prefix} 缺少 gold.document_name")
            continue

        doc_path = CORPUS_DIR / doc_name
        if not doc_path.is_file():
            errors.append(f"{prefix} 语料不存在：{doc_name}")
            continue

        if doc_name not in doc_cache:
            doc_cache[doc_name] = doc_path.read_text(encoding="utf-8")
        doc_text = doc_cache[doc_name]

        if not anchors:
            errors.append(f"{prefix} gold.anchors 为空")
        for anchor in anchors:
            if not isinstance(anchor, str) or not anchor.strip():
                errors.append(f"{prefix} 存在空锚点")
            elif anchor not in doc_text:
                errors.append(f"{prefix} 锚点未在 {doc_name} 中逐字命中：{anchor}")

        category = item.get("category")
        if category not in REQUIRED_CATEGORIES:
            errors.append(f"{prefix} category 非法：{category}")
        else:
            category_counts[category] += 1

        if category == "multi_hop" and len(anchors) < 2:
            errors.append(f"{prefix} multi_hop 至少需要 2 个锚点")

        if not item.get("reference_answer"):
            errors.append(f"{prefix} 缺少 reference_answer")

        if "answer" in item:
            warnings.append(f"{prefix} 使用了 answer 字段，会触发引用质量诊断，建议改为 reference_answer")

        per_doc_counts[doc_name] += 1

    if len(items) < 50:
        errors.append(f"黄金集只有 {len(items)} 条，至少需要 50 条")

    if len(doc_cache) < 3:
        errors.append(f"只覆盖了 {len(doc_cache)} 篇语料，至少需要 3 篇")

    print(f"条目数：{len(items)}")
    print(f"语料数：{len(doc_cache)}")
    print("分类分布：" + "，".join(f"{k}={v}" for k, v in sorted(category_counts.items())))
    print("语料分布：" + "，".join(f"{k}={v}" for k, v in sorted(per_doc_counts.items())))

    for warning in warnings:
        print(f"[WARN] {warning}")
    for error in errors:
        print(f"[ERROR] {error}")

    if errors:
        print(f"\n校验失败：{len(errors)} 个错误")
        return 1
    print("\n校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
