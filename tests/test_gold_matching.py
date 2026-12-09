import os
import sys


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from eval.gold_matching import is_gold_hit, matched_anchors, normalize_anchors


def _result(text="", document_id="doc-1", chunk_index=3):
    return {
        "score": 0.9,
        "payload": {
            "document_id": document_id,
            "chunk_index": chunk_index,
            "text": text,
        },
    }


def test_normalize_anchors_drops_empty_and_duplicates():
    assert normalize_anchors(["  a ", "", None, "a", "b"]) == ["a", "b"]


def test_matched_anchors_returns_all_hits():
    text = "RRF 使用 weight / (k + rank) 累加分数。"
    assert matched_anchors(text, ["weight / (k + rank)", "BM25"]) == ["weight / (k + rank)"]


def test_is_gold_hit_by_chunk_index_when_no_anchors():
    assert is_gold_hit(_result(), "doc-1", [3]) is True
    assert is_gold_hit(_result(), "doc-1", [4]) is False
    assert is_gold_hit(_result(document_id="doc-2"), "doc-1", [3]) is False


def test_is_gold_hit_by_anchor_ignores_chunk_index():
    result = _result(text="文档里写着：四级降级最后一级是安全空返回。", chunk_index=99)
    assert is_gold_hit(result, "doc-1", [], ["安全空返回"]) is True
    assert is_gold_hit(result, "doc-1", [], ["查询重写"]) is False


def test_is_gold_hit_requires_document_match_even_with_anchor():
    result = _result(text="安全空返回", document_id="doc-2")
    assert is_gold_hit(result, "doc-1", [], ["安全空返回"]) is False
