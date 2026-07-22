"""
检索监控模块

====================================================================
【本次开发新增】agent-rag-system 检索增强模块
记录每次检索的延迟、命中率、各检索通道贡献率。
接入现有 utils/monitoring.py 的 PerformanceMonitor 基础设施。
====================================================================

特性：
1. 检索延迟分位数统计（P50/P95/P99）
2. 命中率追踪（hit_rate：有结果的查询占比）
3. 各检索通道贡献率（vector/BM25/graph/rerank）
4. 慢检索告警（可配置阈值）
5. 线程安全的内存环形缓冲区
"""

from __future__ import annotations

import os
import time
import threading
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from collections import deque

from utils.logger import logger


@dataclass
class RetrievalMetrics:
    """单次检索的监控指标"""
    query_hash: str = ""
    timestamp: float = 0.0
    total_latency_ms: float = 0.0
    vector_latency_ms: float = 0.0
    bm25_latency_ms: float = 0.0
    graph_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    total_results: int = 0
    vector_results: int = 0
    bm25_results: int = 0
    graph_results: int = 0
    hit: bool = False  # 是否有结果返回
    degradation_triggered: bool = False
    degradation_level: int = 0
    error: Optional[str] = None


class RetrievalMonitor:
    """
    检索监控器

    用法:
        monitor = RetrievalMonitor()
        monitor.record(metrics)
        stats = monitor.get_stats()
        # stats = {"p50_ms": 120, "p95_ms": 350, "hit_rate": 0.92, ...}
    """

    def __init__(
        self,
        buffer_size: int = 1000,
        slow_threshold_ms: float = 500.0,
        enabled: Optional[bool] = None,
    ):
        """
        Args:
            buffer_size: 环形缓冲区容量
            slow_threshold_ms: 慢检索告警阈值（毫秒）
            enabled: 是否启用（默认读环境变量 RETRIEVAL_MONITORING_ENABLED）
        """
        self.buffer_size = int(os.getenv("RETRIEVAL_MONITOR_BUFFER_SIZE", str(buffer_size)))
        self.slow_threshold_ms = float(
            os.getenv("RETRIEVAL_SLOW_THRESHOLD_MS", str(slow_threshold_ms))
        )

        if enabled is None:
            self.enabled = os.getenv("RETRIEVAL_MONITORING_ENABLED", "1").strip().lower() in (
                "1", "true", "yes", "y", "on"
            )
        else:
            self.enabled = bool(enabled)

        self._lock = threading.Lock()
        self._buffer: deque[RetrievalMetrics] = deque(maxlen=self.buffer_size)
        self._total_queries = 0
        self._total_hits = 0
        self._total_errors = 0
        self._degradation_count = 0

    # ============================================================
    # 记录
    # ============================================================

    def record(self, metrics: RetrievalMetrics) -> None:
        """记录一次检索指标"""
        if not self.enabled:
            return

        with self._lock:
            self._buffer.append(metrics)
            self._total_queries += 1
            if metrics.hit:
                self._total_hits += 1
            if metrics.error:
                self._total_errors += 1
            if metrics.degradation_triggered:
                self._degradation_count += 1

        # 慢检索告警
        if metrics.total_latency_ms > self.slow_threshold_ms:
            logger.warning(
                f"慢检索告警: {metrics.total_latency_ms:.0f}ms "
                f"(threshold={self.slow_threshold_ms}ms), "
                f"results={metrics.total_results}, "
                f"vec={metrics.vector_latency_ms:.0f}ms, "
                f"bm25={metrics.bm25_latency_ms:.0f}ms, "
                f"graph={metrics.graph_latency_ms:.0f}ms, "
                f"rerank={metrics.rerank_latency_ms:.0f}ms"
            )

    # ============================================================
    # 统计
    # ============================================================

    def get_stats(self) -> Dict[str, Any]:
        """获取当前监控统计"""
        with self._lock:
            records = list(self._buffer)

        if not records:
            return {
                "enabled": self.enabled,
                "total_queries": self._total_queries,
                "total_hits": self._total_hits,
                "hit_rate": 0.0,
                "total_errors": self._total_errors,
                "degradation_count": self._degradation_count,
                "latency_p50_ms": 0.0,
                "latency_p95_ms": 0.0,
                "latency_p99_ms": 0.0,
                "latency_avg_ms": 0.0,
                "buffer_size": self.buffer_size,
                "buffer_used": 0,
            }

        latencies = sorted([r.total_latency_ms for r in records])
        hit_count = sum(1 for r in records if r.hit)

        return {
            "enabled": self.enabled,
            "total_queries": self._total_queries,
            "total_hits": self._total_hits,
            "hit_rate": round(self._total_hits / max(self._total_queries, 1), 4),
            "total_errors": self._total_errors,
            "degradation_count": self._degradation_count,
            "degradation_rate": round(self._degradation_count / max(self._total_queries, 1), 4),
            "latency_p50_ms": round(self._percentile(latencies, 50), 1),
            "latency_p95_ms": round(self._percentile(latencies, 95), 1),
            "latency_p99_ms": round(self._percentile(latencies, 99), 1),
            "latency_avg_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "latency_min_ms": round(min(latencies), 1) if latencies else 0.0,
            "latency_max_ms": round(max(latencies), 1) if latencies else 0.0,
            "buffer_size": self.buffer_size,
            "buffer_used": len(records),
            "channel_contributions": self._channel_contributions(records),
        }

    def get_recent(self, n: int = 10) -> List[Dict[str, Any]]:
        """获取最近 n 条检索记录"""
        with self._lock:
            records = list(self._buffer)[-n:]
        return [
            {
                "timestamp": r.timestamp,
                "total_latency_ms": round(r.total_latency_ms, 1),
                "total_results": r.total_results,
                "hit": r.hit,
                "degradation_level": r.degradation_level,
                "error": r.error,
            }
            for r in records
        ]

    def reset(self) -> None:
        """重置所有统计"""
        with self._lock:
            self._buffer.clear()
            self._total_queries = 0
            self._total_hits = 0
            self._total_errors = 0
            self._degradation_count = 0

    # ============================================================
    # 辅助
    # ============================================================

    @staticmethod
    def _percentile(sorted_data: List[float], p: float) -> float:
        """计算百分位数"""
        if not sorted_data:
            return 0.0
        k = (len(sorted_data) - 1) * p / 100.0
        f = int(k)
        c = k - f
        if f + 1 < len(sorted_data):
            return sorted_data[f] + c * (sorted_data[f + 1] - sorted_data[f])
        return sorted_data[f]

    @staticmethod
    def _channel_contributions(records: List[RetrievalMetrics]) -> Dict[str, Any]:
        """计算各检索通道贡献统计"""
        if not records:
            return {}

        vec_active = sum(1 for r in records if r.vector_results > 0)
        bm25_active = sum(1 for r in records if r.bm25_results > 0)
        graph_active = sum(1 for r in records if r.graph_results > 0)
        n = len(records)

        return {
            "vector_contribution_rate": round(vec_active / n, 4),
            "bm25_contribution_rate": round(bm25_active / n, 4),
            "graph_contribution_rate": round(graph_active / n, 4),
            "vector_avg_results": round(
                sum(r.vector_results for r in records) / n, 1
            ),
            "bm25_avg_results": round(
                sum(r.bm25_results for r in records) / n, 1
            ),
            "graph_avg_results": round(
                sum(r.graph_results for r in records) / n, 1
            ),
            "vector_avg_latency_ms": round(
                sum(r.vector_latency_ms for r in records if r.vector_latency_ms > 0) / max(vec_active, 1), 1
            ),
            "bm25_avg_latency_ms": round(
                sum(r.bm25_latency_ms for r in records if r.bm25_latency_ms > 0) / max(bm25_active, 1), 1
            ),
        }


# ============================================================
# 全局单例
# ============================================================
retrieval_monitor = RetrievalMonitor()


# ============================================================
# 装饰器 / 上下文管理器
# ============================================================

class MonitorRetrievalContext:
    """检索监控上下文管理器 — 自动记录检索耗时和结果"""

    def __init__(self, query: str = "", monitor: Optional[RetrievalMonitor] = None):
        self._query = query
        self._monitor = monitor or retrieval_monitor
        self._t0: float = 0.0
        self._vector_start: float = 0.0
        self._vector_latency: float = 0.0
        self._bm25_latency: float = 0.0
        self._graph_latency: float = 0.0
        self._rerank_latency: float = 0.0
        self._vector_results: int = 0
        self._bm25_results: int = 0
        self._graph_results: int = 0
        self._total_results: int = 0
        self._degradation_triggered: bool = False
        self._degradation_level: int = 0
        self._error: Optional[str] = None

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        total_latency = (time.time() - self._t0) * 1000
        metrics = RetrievalMetrics(
            query_hash=hash(self._query) if self._query else "",
            timestamp=self._t0,
            total_latency_ms=total_latency,
            vector_latency_ms=self._vector_latency,
            bm25_latency_ms=self._bm25_latency,
            graph_latency_ms=self._graph_latency,
            rerank_latency_ms=self._rerank_latency,
            total_results=self._total_results,
            vector_results=self._vector_results,
            bm25_results=self._bm25_results,
            graph_results=self._graph_results,
            hit=self._total_results > 0,
            degradation_triggered=self._degradation_triggered,
            degradation_level=self._degradation_level,
            error=str(exc_val) if exc_val else None,
        )
        self._monitor.record(metrics)
        return False  # 不抑制异常

    # --- 通道计时 API ---

    def start_vector(self) -> None:
        self._vector_start = time.time()

    def end_vector(self, result_count: int = 0) -> None:
        self._vector_latency = (time.time() - self._vector_start) * 1000
        self._vector_results = result_count

    def start_bm25(self) -> None:
        self._bm25_start = time.time()

    def end_bm25(self, result_count: int = 0) -> None:
        self._bm25_latency = (time.time() - self._bm25_start) * 1000
        self._bm25_results = result_count

    def start_graph(self) -> None:
        self._graph_start = time.time()

    def end_graph(self, result_count: int = 0) -> None:
        self._graph_latency = (time.time() - self._graph_start) * 1000
        self._graph_results = result_count

    def start_rerank(self) -> None:
        self._rerank_start = time.time()

    def end_rerank(self) -> None:
        self._rerank_latency = (time.time() - self._rerank_start) * 1000

    def set_total_results(self, count: int) -> None:
        self._total_results = count

    def set_degradation(self, triggered: bool, level: int = 0) -> None:
        self._degradation_triggered = triggered
        self._degradation_level = level


async def monitor_retrieval_async(query: str, coro, monitor: Optional[RetrievalMonitor] = None):
    """
    异步检索监控包装器

    用法:
        results = await monitor_retrieval_async(
            "Python GIL",
            retriever.retrieve_async("Python GIL")
        )
    """
    mon = monitor or retrieval_monitor
    t0 = time.time()
    try:
        results = await coro
        total_latency = (time.time() - t0) * 1000
        metrics = RetrievalMetrics(
            query_hash=str(hash(query)),
            timestamp=t0,
            total_latency_ms=total_latency,
            total_results=len(results) if results else 0,
            hit=bool(results),
        )
        mon.record(metrics)
        return results
    except Exception as e:
        total_latency = (time.time() - t0) * 1000
        metrics = RetrievalMetrics(
            query_hash=str(hash(query)),
            timestamp=t0,
            total_latency_ms=total_latency,
            error=str(e),
        )
        mon.record(metrics)
        raise
