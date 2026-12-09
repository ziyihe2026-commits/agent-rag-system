import os
import sys


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from retrieval.fusion import (
    count_channel_hits,
    get_channel_contribution_summary,
    merge_results_rrf,
)


def _result(chunk_id: str, score: float = 0.9) -> dict:
    return {
        "id": chunk_id,
        "score": score,
        "payload": {
            "chunk_id": chunk_id,
            "text": f"text-{chunk_id}",
            "document_id": "doc-1",
        },
    }


def test_rrf_merges_by_rank_and_sums_scores():
    merged = merge_results_rrf(
        [
            ("vector", [_result("a"), _result("b")], 1.0),
            ("bm25", [_result("b"), _result("c")], 1.0),
        ],
        rrf_k=60,
    )

    ids = [item["payload"]["chunk_id"] for item in merged]
    assert ids == ["b", "a", "c"]

    by_id = {item["payload"]["chunk_id"]: item for item in merged}
    assert abs(by_id["b"]["score"] - (1 / 62 + 1 / 61)) < 1e-9
    assert abs(by_id["a"]["score"] - 1 / 61) < 1e-9
    assert abs(by_id["c"]["score"] - 1 / 62) < 1e-9

    # 同一 chunk 命中多个通道时，保留全部来源并标记为 hybrid
    assert by_id["b"]["retrieval_types"] == ["vector", "bm25"]
    assert by_id["b"]["payload"]["retrieval_type"] == "hybrid"
    assert by_id["b"]["raw_scores"] == {"vector": 0.9, "bm25": 0.9}


def test_rrf_respects_channel_weight():
    merged = merge_results_rrf(
        [
            ("vector", [_result("a")], 1.0),
            ("graph", [_result("b")], 2.0),
        ],
        rrf_k=10,
    )

    assert merged[0]["payload"]["chunk_id"] == "b"
    assert abs(merged[0]["score"] - 2 / 11) < 1e-9
    assert abs(merged[1]["score"] - 1 / 11) < 1e-9


def test_rrf_custom_k_changes_score_scale():
    default = merge_results_rrf([("vector", [_result("a")], 1.0)], rrf_k=60)
    custom = merge_results_rrf([("vector", [_result("a")], 1.0)], rrf_k=10)

    assert custom[0]["score"] > default[0]["score"]
    assert abs(custom[0]["score"] - 1 / 11) < 1e-9


def test_rrf_skips_results_without_identifier():
    merged = merge_results_rrf(
        [
            (
                "vector",
                [
                    {"id": "", "payload": {}},
                    {"id": "only-id", "payload": {}},
                ],
                1.0,
            ),
        ],
        rrf_k=60,
    )

    assert len(merged) == 1
    assert merged[0]["payload"]["chunk_id"] == "only-id"


def test_channel_hit_counts_and_overlap_summary():
    merged = merge_results_rrf(
        [
            ("vector", [_result("a"), _result("b")], 1.0),
            ("bm25", [_result("b"), _result("c")], 1.0),
        ],
        rrf_k=60,
    )

    assert count_channel_hits(merged) == {"vector": 2, "bm25": 2}

    summary = get_channel_contribution_summary(merged)
    assert summary["total_unique_results"] == 3
    assert summary["channel_hits"] == {"vector": 2, "bm25": 2}
    # 1 条结果同时命中两个通道，3 条唯一结果 → 重叠率 1/3
    assert summary["hybrid_overlap_rate"] == 0.3333


def test_empty_input_returns_empty_summary():
    assert merge_results_rrf([], rrf_k=60) == []
    assert get_channel_contribution_summary([]) == {
        "total_unique_results": 0,
        "channel_hits": {},
        "hybrid_overlap_rate": 0.0,
    }
