"""
边界保护规则引擎 — 规则分片的边界保护规则集

====================================================================
【本次开发新增】agent-rag-system 混合分块增强模块
基于现有 HybridChunker 的正则模式，抽取为可独立配置的规则引擎。
====================================================================

特性：
1. 可配置优先级的保护规则（代码块 > 公式 > 表格 > 引用块）
2. 规则匹配结果携带 (start, end, rule_name, priority) 元组
3. 重叠检测与消解：高优先级规则覆盖低优先级
4. 支持动态注册/移除规则
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable


@dataclass
class BoundaryRule:
    """单条边界保护规则"""

    name: str
    pattern: re.Pattern
    priority: int = 0  # 数值越大优先级越高
    description: str = ""


@dataclass
class RuleMatch:
    """规则匹配结果"""

    start: int
    end: int
    rule_name: str
    priority: int
    text: str = ""


# ============================================================
# 预置规则集
# ============================================================

def _build_default_rules() -> List[BoundaryRule]:
    """构建默认边界保护规则集"""
    return [
        BoundaryRule(
            name="code_block_fenced",
            pattern=re.compile(r"```[\s\S]*?```"),
            priority=100,
            description="围栏代码块 (```...```)",
        ),
        BoundaryRule(
            name="code_block_indented",
            pattern=re.compile(r"(?:^|\n)( {4,}|\t+)(?:def |class |function |const |let |var |import |from |export |async |await |return |if |for |while )[\s\S]*?(?=\n(?!\1)|\Z)", re.MULTILINE),
            priority=90,
            description="缩进代码块",
        ),
        BoundaryRule(
            name="formula_display",
            pattern=re.compile(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]"),
            priority=80,
            description="行间公式 ($$...$$ 或 \\[...\\])",
        ),
        BoundaryRule(
            name="formula_environment",
            pattern=re.compile(r"\\begin\{(?:equation|align|matrix|cases|array|gather|multline)\}[\s\S]*?\\end\{\1\}", re.IGNORECASE),
            priority=80,
            description="LaTeX 公式环境",
        ),
        BoundaryRule(
            name="markdown_table",
            pattern=re.compile(r"(?:^\|.+\|(?:\r?\n|$)){2,}", re.MULTILINE),
            priority=70,
            description="Markdown 表格（连续的 | 行）",
        ),
        BoundaryRule(
            name="html_table",
            pattern=re.compile(r"<table[\s>][\s\S]*?</table>", re.IGNORECASE),
            priority=70,
            description="HTML 表格",
        ),
        BoundaryRule(
            name="blockquote",
            pattern=re.compile(r"(?:^>.*(?:\r?\n|$))+", re.MULTILINE),
            priority=50,
            description="引用块 (>)",
        ),
        BoundaryRule(
            name="horizontal_rule",
            pattern=re.compile(r"^(?:-{3,}|_{3,}|\*{3,})\s*$", re.MULTILINE),
            priority=30,
            description="水平分割线",
        ),
    ]


class BoundaryRuleEngine:
    """
    边界保护规则引擎

    用法:
        engine = BoundaryRuleEngine()
        matches = engine.scan(text)
        protected_ranges = engine.get_protected_ranges(text)
        text_segments = engine.split_with_protection(text)
    """

    def __init__(self, rules: Optional[List[BoundaryRule]] = None):
        """
        Args:
            rules: 规则列表，默认使用预置规则集
        """
        self._rules: List[BoundaryRule] = list(rules or _build_default_rules())
        # 按优先级降序排列
        self._rules.sort(key=lambda r: r.priority, reverse=True)

    @property
    def rules(self) -> List[BoundaryRule]:
        return list(self._rules)

    def add_rule(self, rule: BoundaryRule) -> None:
        """动态添加规则，保持优先级排序"""
        self._rules.append(rule)
        self._rules.sort(key=lambda r: r.priority, reverse=True)

    def remove_rule(self, name: str) -> bool:
        """按名称移除规则，返回是否找到并移除"""
        before = len(self._rules)
        self._rules = [r for r in self._rules if r.name != name]
        return len(self._rules) < before

    def scan(self, text: str) -> List[RuleMatch]:
        """
        扫描文本，返回所有规则匹配（已做重叠消解）

        重叠消解策略：
        - 高优先级规则覆盖低优先级
        - 同优先级时，保留先匹配到的（更长的优先）
        """
        if not text:
            return []

        # 收集所有匹配
        raw_matches: List[RuleMatch] = []
        for rule in self._rules:
            for m in rule.pattern.finditer(text):
                raw_matches.append(RuleMatch(
                    start=m.start(),
                    end=m.end(),
                    rule_name=rule.name,
                    priority=rule.priority,
                    text=text[m.start():m.end()],
                ))

        if not raw_matches:
            return []

        # 按优先级降序 -> 长度降序 -> 起始位置升序 排序
        raw_matches.sort(key=lambda m: (-m.priority, -(m.end - m.start), m.start))

        # 重叠消解：贪心选择
        resolved: List[RuleMatch] = []
        occupied: List[Tuple[int, int]] = []

        for match in raw_matches:
            # 检查是否与已保留的范围重叠
            overlap = False
            for occ_start, occ_end in occupied:
                if max(match.start, occ_start) < min(match.end, occ_end):
                    overlap = True
                    break
            if not overlap:
                resolved.append(match)
                occupied.append((match.start, match.end))

        # 按文本位置排序输出
        resolved.sort(key=lambda m: m.start)
        return resolved

    def get_protected_ranges(self, text: str) -> List[Tuple[int, int, str]]:
        """
        获取文本中受保护的范围列表

        Returns:
            [(start, end, rule_name), ...] 按起始位置排序
        """
        matches = self.scan(text)
        return [(m.start, m.end, m.rule_name) for m in matches]

    def split_with_protection(self, text: str) -> List[Dict[str, str]]:
        """
        按保护规则拆分文本为片段列表

        返回结构与现有 HybridChunker._extract_special_blocks() 兼容：
            [{"type": "code"|"formula"|"table"|"text", "text": "..."}, ...]

        chunk_type 映射规则名到内容类型
        """
        matches = self.scan(text)
        if not matches:
            return [{"type": "text", "text": text}]

        # 规则名 -> chunk_type 映射
        type_map = {
            "code_block_fenced": "code",
            "code_block_indented": "code",
            "formula_display": "formula",
            "formula_environment": "formula",
            "markdown_table": "table",
            "html_table": "table",
            "blockquote": "text",  # 引用块不作为独立特殊类型
            "horizontal_rule": "text",
        }

        result: List[Dict[str, str]] = []
        last_pos = 0

        for match in matches:
            # 前面的普通文本
            if match.start > last_pos:
                text_segment = text[last_pos:match.start]
                if text_segment.strip():
                    result.append({"type": "text", "text": text_segment})

            # 保护块
            chunk_type = type_map.get(match.rule_name, "text")
            result.append({"type": chunk_type, "text": match.text})
            last_pos = match.end

        # 尾部剩余文本
        if last_pos < len(text):
            text_segment = text[last_pos:]
            if text_segment.strip():
                result.append({"type": "text", "text": text_segment})

        return result
