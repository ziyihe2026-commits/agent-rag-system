"""与分块方式无关的黄金证据匹配。

传统做法要求数据集硬编码 chunk_indices，一旦调整 chunk size 或分块器，
标注全部失效。这里支持用 anchor（原文中的一段连续文本）标注黄金证据：
只要召回 chunk 的正文包含该 anchor，就算命中。两种方式可以混用。
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence


def normalize_anchors(anchors: Optional[Iterable[Any]]) -> List[str]:
    """去空、去重，保持原始顺序。"""
    out: List[str] = []
    for anchor in anchors or []:
        text = str(anchor or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def matched_anchors(text: str, anchors: Optional[Iterable[Any]]) -> List[str]:
    """返回 text 中包含的 anchor 列表。"""
    if not text:
        return []
    return [anchor for anchor in normalize_anchors(anchors) if anchor in text]


def is_gold_hit(
    result: Dict[str, Any],
    gold_doc: str,
    gold_indices: Optional[Sequence[int]] = None,
    gold_anchors: Optional[Iterable[Any]] = None,
) -> bool:
    """判断单条召回结果是否命中黄金证据。

    命中条件：document_id 一致，且（chunk_index 在标注集合内，
    或 chunk 正文包含任一 anchor）。
    """
    payload = result.get("payload", {}) or {}
    if payload.get("document_id") != gold_doc:
        return False

    text = str(payload.get("text") or "")
    if matched_anchors(text, gold_anchors):
        return True

    chunk_index = payload.get("chunk_index")
    return isinstance(chunk_index, int) and chunk_index in set(gold_indices or [])
