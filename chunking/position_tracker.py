"""
分块位置元数据追踪器

====================================================================
【本次开发新增】agent-rag-system 混合分块增强模块
为每个 chunk 计算字符偏移、行号范围等位置元数据。
====================================================================

特性：
1. 基于原始文档文本计算 char_offset（绝对字符偏移）
2. 计算 line_start / line_end（行号范围）
3. 支持增量追踪（多次调用 add_chunk 累加偏移）
4. 输出格式与现有 utils/chunk_metadata.py 兼容
"""

from __future__ import annotations

from typing import List, Dict, Any, Optional, Tuple


class PositionTracker:
    """
    分块位置追踪器

    用法:
        tracker = PositionTracker(original_text=document_text)
        for chunk_text in chunks:
            meta = tracker.track(chunk_text)
            # meta = {"char_offset": 0, "line_start": 1, "line_end": 3, "char_start": 0, "char_end": 150}
    """

    def __init__(self, original_text: str = ""):
        """
        Args:
            original_text: 原始文档全文，用于计算行号映射
        """
        self._original_text = original_text or ""
        self._cursor = 0  # 当前已追踪到的字符偏移
        self._line_offsets = self._build_line_offsets(self._original_text)

    # ============================================================
    # 行号映射
    # ============================================================

    @staticmethod
    def _build_line_offsets(text: str) -> List[int]:
        """构建每行起始字符偏移列表"""
        if not text:
            return [0]
        offsets = [0]
        for i, ch in enumerate(text):
            if ch == "\n":
                offsets.append(i + 1)
        return offsets

    def _char_to_line(self, char_pos: int) -> int:
        """字符偏移 → 行号（1-based）"""
        if not self._line_offsets:
            return 1
        # 二分查找
        lo, hi = 0, len(self._line_offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._line_offsets[mid] <= char_pos:
                lo = mid + 1
            else:
                hi = mid - 1
        return hi + 1  # 1-based

    # ============================================================
    # 位置追踪
    # ============================================================

    def track(self, chunk_text: str) -> Dict[str, Any]:
        """
        追踪单个 chunk 在原文中的位置

        Args:
            chunk_text: chunk 文本内容

        Returns:
            {
                "char_start": int,      # chunk 在原文中的起始字符偏移
                "char_end": int,        # chunk 在原文中的结束字符偏移
                "line_start": int,      # 起始行号（1-based）
                "line_end": int,        # 结束行号（1-based）
                "char_offset": int,     # 等同于 char_start（兼容现有命名）
                "line_range": [int, int],  # [line_start, line_end]
            }

        Note:
            如果 original_text 未提供，则在原文中查找 chunk_text 的首次出现位置；
            如果找不到，则使用光标累加方式估算。
        """
        chunk_len = len(chunk_text)

        if self._original_text:
            # 优先在原文中精确查找
            start = self._original_text.find(chunk_text, max(0, self._cursor - 200))
            if start >= 0:
                end = start + chunk_len
                self._cursor = end
            else:
                # 回退：尝试查找前120个字符
                needle = chunk_text[:min(chunk_len, 120)].strip()
                start = self._original_text.find(needle, self._cursor) if needle else -1
                if start >= 0:
                    end = start + chunk_len
                    self._cursor = end
                else:
                    # 最终回退：光标累加
                    start = self._cursor
                    end = start + chunk_len
                    self._cursor = end
        else:
            # 无原文时纯光标累加
            start = self._cursor
            end = start + chunk_len
            self._cursor = end

        line_start = self._char_to_line(start)
        line_end = self._char_to_line(max(end - 1, start))  # end-1 确保不跨行

        return {
            "char_start": start,
            "char_end": end,
            "line_start": line_start,
            "line_end": line_end,
            "char_offset": start,
            "line_range": [line_start, line_end],
        }

    def track_batch(self, chunks: List[str]) -> List[Dict[str, Any]]:
        """批量追踪多个 chunk 的位置"""
        return [self.track(text) for text in chunks]

    def reset(self, original_text: str = "") -> None:
        """重置追踪器状态"""
        self._original_text = original_text or ""
        self._cursor = 0
        self._line_offsets = self._build_line_offsets(self._original_text)

    @property
    def cursor(self) -> int:
        """当前追踪到的字符偏移"""
        return self._cursor


def compute_position_metadata(
    text: str,
    original_text: str,
    start_offset: int = 0,
) -> Dict[str, Any]:
    """
    便捷函数：计算单个文本片段的位置元数据（无状态）

    Args:
        text: 要定位的文本
        original_text: 原始文档全文
        start_offset: 搜索起始偏移

    Returns:
        位置元数据字典
    """
    if not original_text:
        return {
            "char_start": start_offset,
            "char_end": start_offset + len(text),
            "line_start": 1,
            "line_end": 1,
            "char_offset": start_offset,
            "line_range": [1, 1],
        }

    # 查找文本在原文中的位置
    pos = original_text.find(text, start_offset)
    if pos < 0:
        needle = text[:min(len(text), 120)].strip()
        pos = original_text.find(needle, start_offset) if needle else -1
    if pos < 0:
        pos = start_offset

    char_start = pos
    char_end = pos + len(text)

    # 计算行号
    line_start = original_text[:char_start].count("\n") + 1 if char_start > 0 else 1
    line_end = original_text[:char_end].count("\n") + 1

    return {
        "char_start": char_start,
        "char_end": char_end,
        "line_start": line_start,
        "line_end": line_end,
        "char_offset": char_start,
        "line_range": [line_start, line_end],
    }
