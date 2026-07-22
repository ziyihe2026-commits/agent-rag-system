"""
检索降级策略

====================================================================
【本次开发新增】agent-rag-system 检索增强模块
当混合检索返回结果不足时，触发分级降级策略，避免强行拼接无关上下文。
====================================================================

降级链路：
  Level 0: 全量混合检索（向量 + BM25 + 图谱 + RRF 融合 + 重排）
  Level 1: 放宽阈值 → 降低 score_threshold，扩大 prefetch_k
  Level 2: 查询重写 → 使用 QueryPlanner 重写更通用的查询
  Level 3: 仅 BM25 → 回退到纯关键词检索（不依赖向量质量）
  Level 4: 安全空返回 → 返回空列表 + 降级诊断信息
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable, Awaitable

from utils.logger import logger


@dataclass
class DegradationResult:
    """降级策略执行结果"""
    results: List[Dict[str, Any]]
    degradation_level: int = 0
    triggered: bool = False
    original_result_count: int = 0
    final_result_count: int = 0
    latency_ms: float = 0.0
    levels_attempted: List[int] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class DegradationStrategy:
    """
    检索降级策略

    用法:
        strategy = DegradationStrategy(min_results=3, score_threshold=0.35)
        result = await strategy.apply(
            query="...",
            primary_retrieve=retriever.retrieve_async,
        )
        if result.triggered:
            logger.warning(f"降级触发: level={result.degradation_level}")
    """

    def __init__(
        self,
        min_results: int = 3,
        score_threshold: float = 0.35,
        degradation_min_score: float = 0.25,
        max_retries: int = 2,
        enabled: Optional[bool] = None,
    ):
        """
        Args:
            min_results: 触发降级的最小结果数阈值
            score_threshold: 正常检索的分数阈值
            degradation_min_score: 降级后的最低分数阈值
            max_retries: 最大降级重试层级数
            enabled: 是否启用降级策略（默认读环境变量 RETRIEVAL_DEGRADATION_ENABLED）
        """
        self.min_results = int(os.getenv("RETRIEVAL_MIN_RESULTS_THRESHOLD", str(min_results)))
        self.score_threshold = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", str(score_threshold)))
        self.degradation_min_score = float(
            os.getenv("RETRIEVAL_DEGRADATION_MIN_SCORE", str(degradation_min_score))
        )
        self.max_retries = int(os.getenv("RETRIEVAL_DEGRADATION_MAX_RETRIES", str(max_retries)))

        if enabled is None:
            self.enabled = os.getenv("RETRIEVAL_DEGRADATION_ENABLED", "1").strip().lower() in (
                "1", "true", "yes", "y", "on"
            )
        else:
            self.enabled = bool(enabled)

    # ============================================================
    # 主入口
    # ============================================================

    async def apply(
        self,
        query: str,
        primary_results: List[Dict[str, Any]],
        retriever: Any = None,
        query_rewriter: Optional[Callable[[str], Awaitable[List[str]]]] = None,
        **retriever_kwargs,
    ) -> DegradationResult:
        """
        应用降级策略

        Args:
            query: 原始查询文本
            primary_results: 主检索结果
            retriever: RAGRetriever 实例或 async callable(query, **kwargs) → List[Dict]
            query_rewriter: 可选查询重写函数 async (query) → List[str]
            **retriever_kwargs: 传递给 retriever 的额外参数

        Returns:
            DegradationResult 包含最终结果和降级诊断信息
        """
        t0 = time.time()
        levels_attempted: List[int] = [0]
        original_count = len(primary_results)

        # 检查是否需要降级
        if not self.enabled:
            return DegradationResult(
                results=primary_results,
                degradation_level=0,
                triggered=False,
                original_result_count=original_count,
                final_result_count=len(primary_results),
                latency_ms=(time.time() - t0) * 1000,
                levels_attempted=levels_attempted,
                diagnostics={"reason": "degradation_disabled"},
            )

        # 过滤低于阈值的低质量结果
        qualified = [r for r in primary_results if float(r.get("score", 0)) >= self.degradation_min_score]

        if len(qualified) >= self.min_results:
            # 结果充足，无需降级
            return DegradationResult(
                results=qualified,
                degradation_level=0,
                triggered=False,
                original_result_count=original_count,
                final_result_count=len(qualified),
                latency_ms=(time.time() - t0) * 1000,
                levels_attempted=levels_attempted,
                diagnostics={"reason": "sufficient_results", "qualified_count": len(qualified)},
            )

        # 触发降级
        logger.warning(
            f"检索降级触发: query='{query[:80]}...', "
            f"original={original_count}, qualified={len(qualified)}, "
            f"threshold={self.min_results}"
        )

        current_results = list(primary_results)

        # ============================================================
        # Level 1: 放宽分数阈值 + 扩大候选池
        # ============================================================
        if retriever and len(levels_attempted) <= self.max_retries:
            try:
                levels_attempted.append(1)
                logger.info("降级 Level 1: 放宽阈值，扩大候选池")
                relaxed_results = await self._retry_with_relaxed_params(
                    query, retriever, **retriever_kwargs
                )
                qualified = [
                    r for r in relaxed_results
                    if float(r.get("score", 0)) >= self.degradation_min_score
                ]
                if len(qualified) >= self.min_results:
                    return DegradationResult(
                        results=qualified,
                        degradation_level=1,
                        triggered=True,
                        original_result_count=original_count,
                        final_result_count=len(qualified),
                        latency_ms=(time.time() - t0) * 1000,
                        levels_attempted=levels_attempted,
                        diagnostics={"reason": "relaxed_threshold_succeeded", "qualified_count": len(qualified)},
                    )
                current_results = relaxed_results
            except Exception as e:
                logger.warning(f"降级 Level 1 失败: {e}")

        # ============================================================
        # Level 2: 查询重写
        # ============================================================
        if query_rewriter and len(levels_attempted) <= self.max_retries:
            try:
                levels_attempted.append(2)
                logger.info("降级 Level 2: 查询重写")
                rewritten_queries = await query_rewriter(query)
                all_rewritten = []
                for rq in rewritten_queries[:3]:  # 最多尝试3个重写查询
                    try:
                        rq_results = await retriever(rq, **retriever_kwargs)
                        all_rewritten.extend(rq_results)
                    except Exception:
                        continue
                qualified = [
                    r for r in all_rewritten
                    if float(r.get("score", 0)) >= self.degradation_min_score
                ]
                if len(qualified) >= self.min_results:
                    return DegradationResult(
                        results=qualified,
                        degradation_level=2,
                        triggered=True,
                        original_result_count=original_count,
                        final_result_count=len(qualified),
                        latency_ms=(time.time() - t0) * 1000,
                        levels_attempted=levels_attempted,
                        diagnostics={"reason": "query_rewrite_succeeded", "qualified_count": len(qualified)},
                    )
                if all_rewritten:
                    current_results = all_rewritten
            except Exception as e:
                logger.warning(f"降级 Level 2 失败: {e}")

        # ============================================================
        # Level 3: 仅 BM25 关键词检索（回退到最基础的检索方式）
        # ============================================================
        if retriever and hasattr(retriever, "_keyword_search") and len(levels_attempted) <= self.max_retries:
            try:
                levels_attempted.append(3)
                logger.info("降级 Level 3: 回退到纯 BM25 关键词检索")
                bm25_results = await retriever._keyword_search(
                    query, document_id=retriever_kwargs.get("document_id")
                )
                qualified = [
                    r for r in bm25_results
                    if float(r.get("score", 0)) >= self.degradation_min_score
                ]
                if len(qualified) >= max(1, self.min_results // 2):
                    return DegradationResult(
                        results=qualified,
                        degradation_level=3,
                        triggered=True,
                        original_result_count=original_count,
                        final_result_count=len(qualified),
                        latency_ms=(time.time() - t0) * 1000,
                        levels_attempted=levels_attempted,
                        diagnostics={"reason": "bm25_fallback_succeeded", "qualified_count": len(qualified)},
                    )
                if bm25_results:
                    current_results = bm25_results
            except Exception as e:
                logger.warning(f"降级 Level 3 失败: {e}")

        # ============================================================
        # Level 4: 安全空返回 — 不强行拼接无关上下文
        # ============================================================
        levels_attempted.append(4)
        logger.warning(
            f"降级 Level 4: 所有策略均未找到足够结果，安全空返回。"
            f"query='{query[:80]}...'"
        )
        return DegradationResult(
            results=[],  # 安全空返回
            degradation_level=4,
            triggered=True,
            original_result_count=original_count,
            final_result_count=0,
            latency_ms=(time.time() - t0) * 1000,
            levels_attempted=levels_attempted,
            diagnostics={
                "reason": "all_levels_exhausted",
                "safe_empty_return": True,
                "original_count": original_count,
            },
        )

    # ============================================================
    # 辅助方法
    # ============================================================

    async def _retry_with_relaxed_params(
        self, query: str, retriever: Any, **kwargs
    ) -> List[Dict[str, Any]]:
        """Level 1: 放宽参数重试"""
        relaxed_kwargs = dict(kwargs)
        # 不传递 final_k 等限制参数，使用 retriever 默认的更大值
        relaxed_kwargs.pop("final_k", None)
        relaxed_kwargs.pop("top_k", None)

        # 临时降低分数阈值
        original_threshold = getattr(retriever, "score_threshold", self.score_threshold)
        try:
            retriever.score_threshold = max(0.15, original_threshold * 0.5)
            if hasattr(retriever, "retrieve_async"):
                results = await retriever.retrieve_async(query, **relaxed_kwargs)
            else:
                results = await retriever(query, **relaxed_kwargs)
            return results
        finally:
            retriever.score_threshold = original_threshold

    def is_degraded(self, result: DegradationResult) -> bool:
        """检查是否触发了降级"""
        return result.triggered and result.degradation_level > 0

    def safe_empty(self, result: DegradationResult) -> bool:
        """检查是否为安全空返回（Level 4）"""
        return result.degradation_level >= 4 and len(result.results) == 0
