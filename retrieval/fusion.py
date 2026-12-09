"""Pure retrieval result fusion helpers.

【本次开发增强】v1.0.0-rag: 增加通道命中计数
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple


def merge_results_rrf(
    ranked_lists: List[Tuple[str, List[Dict[str, Any]], float]],
    rrf_k: float | None = None,
) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion for heterogeneous retrieval result lists."""
    k = float(rrf_k if rrf_k is not None else os.getenv("RRF_K", "60"))
    result_dict: Dict[str, Dict[str, Any]] = {}

    for modality, results, weight in ranked_lists:
        for rank, res in enumerate(results or [], start=1):
            payload = res.get("payload") or {}
            key = str(payload.get("chunk_id") or res.get("id"))
            if not key:
                continue
            if key not in result_dict:
                copied = dict(res)
                copied["payload"] = dict(payload)
                # 统一以 chunk_id 作为下游可用的稳定标识
                if not copied["payload"].get("chunk_id"):
                    copied["payload"]["chunk_id"] = key
                copied["score"] = 0.0
                copied["combined_score"] = 0.0
                copied["retrieval_types"] = []
                copied["raw_scores"] = {}
                result_dict[key] = copied

            item = result_dict[key]
            item["score"] = float(item.get("score", 0.0) or 0.0) + weight / (k + rank)
            item["combined_score"] = item["score"]
            if modality not in item["retrieval_types"]:
                item["retrieval_types"].append(modality)
            item["payload"]["retrieval_type"] = "hybrid" if len(item["retrieval_types"]) > 1 else modality
            item["payload"]["retrieval_types"] = item["retrieval_types"]
            item["raw_scores"][modality] = res.get("score", 0.0)

    merged = list(result_dict.values())
    merged.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    return merged


# ============================================================
# 【本次开发新增】通道命中计数
# ============================================================

def count_channel_hits(
    merged_results: List[Dict[str, Any]],
) -> Dict[str, int]:
    """
    统计各检索通道在融合结果中的命中数

    Args:
        merged_results: RRF 融合后的结果列表

    Returns:
        {"vector": 12, "bm25": 8, "graph": 3}
    """
    counts: Dict[str, int] = {}
    for item in merged_results:
        retrieval_types = item.get("retrieval_types", [])
        if isinstance(retrieval_types, list):
            for rt in retrieval_types:
                counts[rt] = counts.get(rt, 0) + 1
    return counts


def get_channel_contribution_summary(
    merged_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    获取各检索通道贡献摘要

    Returns:
        {
            "total_unique_results": 20,
            "channel_hits": {"vector": 15, "bm25": 10, "graph": 5},
            "hybrid_overlap_rate": 0.25,  # 多通道共同命中的比例
        }
    """
    total = len(merged_results)
    if total == 0:
        return {"total_unique_results": 0, "channel_hits": {}, "hybrid_overlap_rate": 0.0}

    channel_hits = count_channel_hits(merged_results)
    hybrid_count = sum(
        1 for item in merged_results
        if len(item.get("retrieval_types", [])) > 1
    )

    return {
        "total_unique_results": total,
        "channel_hits": channel_hits,
        "hybrid_overlap_rate": round(hybrid_count / total, 4) if total > 0 else 0.0,
    }
