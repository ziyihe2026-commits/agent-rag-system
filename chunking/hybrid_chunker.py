
import re
import hashlib
import os
from typing import List, Dict, Any, Optional, Tuple
from chunking.base import BaseChunker
from chunking.langchain.semantic_chunker import SemanticChunker
from utils.logger import logger

# ============================================================
# 【本次开发新增】agent-rag-system 混合分块增强
# 引入可配置的边界规则引擎和位置追踪器
# ============================================================
try:
    from chunking.boundary_rules import BoundaryRuleEngine, BoundaryRule
    from chunking.position_tracker import PositionTracker, compute_position_metadata
    _ENHANCED_CHUNKING_AVAILABLE = True
except ImportError:
    _ENHANCED_CHUNKING_AVAILABLE = False
    logger.warning("增强分块模块未找到，回退到基础混合分块模式")


class HybridChunker(BaseChunker):
    """
    混合分块器：规则分块 + 语义分块

    特性：
    1. 基于规则提取代码块、公式和表格，以保持其完整性。
    2. 对普通文本使用基于 Ollama 嵌入的语义分块。
    3. 分块去重。
    4. 细粒度的元数据（content_type、位置信息）。

    【本次开发增强】v1.0.0-rag:
    - 集成 BoundaryRuleEngine 可配置边界保护规则
    - 集成 PositionTracker 输出 char_offset/line_range 位置元数据
    - 支持自定义规则注入
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        semantic_threshold: float = 0.5,
        boundary_engine: Optional[Any] = None,     # 【新增】BoundaryRuleEngine 实例
        position_tracker: Optional[Any] = None,     # 【新增】PositionTracker 实例
        original_text: str = "",                     # 【新增】原始文档全文（用于位置追踪）
    ):
        """
        初始化混合分块器

        Args:
            chunk_size: 目标分块大小（字符数）
            chunk_overlap: 分块重叠大小（字符数）
            semantic_threshold: 语义分块的断点阈值（0-1之间）
            boundary_engine: 【新增】可选自定义 BoundaryRuleEngine
            position_tracker: 【新增】可选自定义 PositionTracker
            original_text: 【新增】原始文档全文
        """
        # 从环境变量读取可配置参数
        self.chunk_size = int(os.getenv("HYBRID_CHUNK_SIZE", str(chunk_size)))
        self.chunk_overlap = int(os.getenv("HYBRID_CHUNK_OVERLAP", str(chunk_overlap)))
        threshold = float(os.getenv("HYBRID_CHUNK_SEMANTIC_THRESHOLD", str(semantic_threshold)))

        # 初始化语义分块器
        self.semantic_chunker = SemanticChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            breakpoint_threshold_amount=threshold
        )

        # ============================================================
        # 【本次开发新增】边界规则引擎集成
        # ============================================================
        if boundary_engine is not None:
            self._boundary_engine = boundary_engine
        elif _ENHANCED_CHUNKING_AVAILABLE:
            self._boundary_engine = BoundaryRuleEngine()
        else:
            self._boundary_engine = None

        # ============================================================
        # 【本次开发新增】位置追踪器集成
        # ============================================================
        if position_tracker is not None:
            self._position_tracker = position_tracker
        elif _ENHANCED_CHUNKING_AVAILABLE and original_text:
            self._position_tracker = PositionTracker(original_text)
        else:
            self._position_tracker = None

        self._original_text = original_text

        # 保留原有正则引擎作为回退（兼容性）
        # 匹配代码块 (```...```)
        self.code_block_pattern = re.compile(r'```[\s\S]*?```')
        # 匹配 LaTeX 公式 ($$...$$ 或 \[...\])
        self.formula_pattern = re.compile(r'\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]')
        # 表格检测：连续的以 | 开头的行
        self.table_pattern = re.compile(r'(?:^\|.*\|(?:\r?\n|$))+', re.MULTILINE)

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        执行混合分块

        Args:
            text: 输入文本
            metadata: 可选元数据

        Returns:
            分块结果列表，包含文本和元数据。
            【本次开发增强】每个 chunk 的 metadata 额外包含:
            - content_type: "code"|"formula"|"table"|"text"
            - char_offset: 在原文中的字符偏移
            - line_range: [line_start, line_end]
            - chunker_type: "hybrid_enhanced" 标记
        """
        if not text or not text.strip():
            return []

        metadata = metadata or {}

        # ============================================================
        # 【本次开发增强】使用 BoundaryRuleEngine 提取特殊块
        # 回退到原有正则引擎
        # ============================================================
        if self._boundary_engine is not None:
            try:
                segments = self._boundary_engine.split_with_protection(text)
                logger.debug(
                    f"BoundaryRuleEngine: {len(segments)} segments, "
                    f"protected={sum(1 for s in segments if s['type'] != 'text')}"
                )
            except Exception as e:
                logger.warning(f"BoundaryRuleEngine 失败，回退原有正则: {e}")
                segments = self._extract_special_blocks(text)
        else:
            segments = self._extract_special_blocks(text)

        # ============================================================
        # 【本次开发增强】初始化位置追踪器（如果尚未初始化）
        # ============================================================
        if self._position_tracker is None and _ENHANCED_CHUNKING_AVAILABLE and text:
            self._position_tracker = PositionTracker(self._original_text or text)
            self._original_text = self._original_text or text

        # 2. 处理分段
        final_chunks = []
        seen_hashes = set()

        for segment in segments:
            seg_type = segment["type"]
            seg_text = segment["text"]

            if not seg_text.strip():
                continue

            chunks_to_add = []

            if seg_type == "text":
                # 对普通文本使用语义分块
                try:
                    text_chunks = self.semantic_chunker.chunk(seg_text, metadata)
                    for chunk in text_chunks:
                        chunk_meta = chunk.get("metadata", {}).copy()
                        chunk_meta["content_type"] = "text"
                        chunks_to_add.append({
                            "text": chunk["text"],
                            "metadata": chunk_meta
                        })
                except Exception as e:
                    logger.error(f"语义分块失败: {e}。回退到简单文本分块。", exc_info=True)
                    chunks_to_add.append({
                        "text": seg_text,
                        "metadata": {**metadata, "content_type": "text"}
                    })
            else:
                # 特殊块作为单个块保留（保持完整性）
                # seg_type 来自 BoundaryRuleEngine.split_with_protection()
                # 可能值: "code", "formula", "table", "text"
                chunks_to_add.append({
                    "text": seg_text,
                    "metadata": {**metadata, "content_type": seg_type}
                })

            # 3. 去重并添加
            for chunk_data in chunks_to_add:
                chunk_text = chunk_data["text"]
                chunk_hash = self._compute_hash(chunk_text)

                if chunk_hash not in seen_hashes:
                    seen_hashes.add(chunk_hash)

                    # ============================================================
                    # 【本次开发增强】附加位置元数据
                    # ============================================================
                    if self._position_tracker is not None:
                        try:
                            pos_meta = self._position_tracker.track(chunk_text)
                            chunk_data["metadata"].update({
                                "char_offset": pos_meta["char_offset"],
                                "char_start": pos_meta["char_start"],
                                "char_end": pos_meta["char_end"],
                                "line_start": pos_meta["line_start"],
                                "line_end": pos_meta["line_end"],
                                "line_range": pos_meta["line_range"],
                            })
                        except Exception as e:
                            logger.debug(f"位置追踪失败: {e}")

                    # 【本次开发增强】标记分块器类型
                    chunk_data["metadata"]["chunker_type"] = "hybrid_enhanced"

                    final_chunks.append(chunk_data)
                else:
                    logger.debug(f"移除重复分块: {chunk_hash[:8]}...")

        return final_chunks

    def _extract_special_blocks(self, text: str) -> List[Dict[str, str]]:
        """
        将文本分割为片段列表：[{"type": "code"|"formula"|"table"|"text", "text": "..."}]
        """
        matches = []
        
        # 辅助函数：检查重叠
        def is_overlapping(start, end, existing_matches):
            for m_start, m_end, _ in existing_matches:
                if max(start, m_start) < min(end, m_end):
                    return True
            return False

        # 查找代码块（最高优先级）
        for m in self.code_block_pattern.finditer(text):
            matches.append((m.start(), m.end(), "code"))
            
        # 查找公式
        for m in self.formula_pattern.finditer(text):
            if not is_overlapping(m.start(), m.end(), matches):
                matches.append((m.start(), m.end(), "formula"))
                
        # 查找表格
        for m in self.table_pattern.finditer(text):
            if not is_overlapping(m.start(), m.end(), matches):
                matches.append((m.start(), m.end(), "table"))
        
        # 按起始位置排序
        matches.sort(key=lambda x: x[0])
        
        # 构建结果列表
        result = []
        last_pos = 0
        
        for start, end, type_ in matches:
            # 添加前面的普通文本
            if start > last_pos:
                text_segment = text[last_pos:start]
                if text_segment.strip():
                    result.append({"type": "text", "text": text_segment})
            
            # 添加特殊块
            result.append({"type": type_, "text": text[start:end]})
            last_pos = end
            
        # 添加剩余文本
        if last_pos < len(text):
            text_segment = text[last_pos:]
            if text_segment.strip():
                result.append({"type": "text", "text": text_segment})
                
        return result

    def _compute_hash(self, text: str) -> str:
        """计算文本的 SHA256 哈希值"""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
