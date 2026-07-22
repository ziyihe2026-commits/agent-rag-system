"""
Planner Agent — 复杂问题拆解

====================================================================
【本次开发新增】agent-rag-system 多智能体流水线
四角色之一：Planner → Coordinator → Expert → Summary

职责：
1. 判断问题复杂度（简单/复杂）
2. 简单问题：直接跳过拆解，减少 token 消耗
3. 复杂问题：输出结构化子问题列表（带依赖关系）
4. 能读取检索降级标记，无相关资料时不强行拆解为假问题

环境变量：
- PLANNER_MODEL: Planner 使用的 LLM 模型（默认 gemma3:1b）
- PLANNER_MAX_SUB_QUESTIONS: 最大子问题数（默认 5）
====================================================================
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, AsyncGenerator

from agents.base.base_agent import BaseAgent
from utils.logger import logger


# ============================================================
# 数据模型
# ============================================================

@dataclass
class SubQuestion:
    """子问题"""
    id: str                           # 唯一标识，如 "q1", "q2"
    text: str                         # 子问题文本
    depends_on: List[str] = field(default_factory=list)  # 依赖的子问题 ID 列表
    priority: int = 1                 # 优先级（1=最高）


@dataclass
class QueryDecomposition:
    """问题拆解结果"""
    original_query: str
    is_complex: bool                  # 是否复杂问题（True=需要多Agent协作）
    sub_questions: List[SubQuestion] = field(default_factory=list)
    reasoning: str = ""               # 拆解理由
    degradation_detected: bool = False  # 是否检测到检索降级标记


# ============================================================
# Planner Agent
# ============================================================

class PlannerAgent(BaseAgent):
    """
    Planner Agent — 复杂问题拆解

    判断问题是否需要多步推理：
    - 简单问题（定义查询、单概念解释等）：返回 is_complex=False
    - 复杂问题（对比分析、多步推理、跨领域综合等）：返回结构化子问题列表

    用法:
        planner = PlannerAgent()
        decomposition = await planner.decompose(
            query="Python GIL 是什么？对多线程有什么影响？如何解决？",
            context={"retrieval_degraded": False, "knowledge_space_ids": [...]}
        )
        if decomposition.is_complex:
            for sq in decomposition.sub_questions:
                print(f"  {sq.id}: {sq.text} (depends on {sq.depends_on})")
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        system_prompt_override: Optional[str] = None,
        max_sub_questions: Optional[int] = None,
    ):
        """
        Args:
            model_name: LLM 模型名（默认读 PLANNER_MODEL 环境变量）
            base_url: Ollama 服务地址
            system_prompt_override: 自定义系统提示词
            max_sub_questions: 最大子问题数（默认读 PLANNER_MAX_SUB_QUESTIONS）
        """
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            system_prompt_override=system_prompt_override,
        )
        self.max_sub_questions = (
            max_sub_questions
            or int(os.getenv("PLANNER_MAX_SUB_QUESTIONS", "5"))
        )

    def get_default_model(self) -> str:
        """获取默认模型名称"""
        return os.getenv("PLANNER_MODEL", "gemma3:1b")

    def get_prompt(self) -> str:
        """获取系统提示词"""
        return """你是一个问题分析专家（Planner），负责判断用户问题的复杂度并进行拆解。

你的核心职责：
1. 判断问题是否**复杂**（需要多步推理、跨领域知识、对比分析等）
2. 简单问题：直接标记为简单，不拆解
3. 复杂问题：拆解为 2-5 个有逻辑依赖的子问题

**复杂度判断标准**：
- 简单（is_complex=false）：单一概念询问、定义查询、简单事实问答、单一检索任务
  例："什么是 Python GIL？"、"Transformer 的注意力机制是什么？"
- 复杂（is_complex=true）：对比分析、多步推理、跨领域综合、需要多个子问题才能回答
  例："Python GIL 对多线程有什么影响？如何解决？"、"对比 BERT 和 GPT 的架构差异及适用场景"

**检索降级识别**：
- 如果上下文中标记了"检索降级"或"未找到相关资料"，应如实反映在拆解结果中
- 不要为无相关资料的问题强行拆解假子问题

**返回格式**（必须是合法 JSON，不要添加任何其他文本）：

简单问题：
{
    "is_complex": false,
    "reasoning": "这是单一概念询问，不需要拆解。"
}

复杂问题：
{
    "is_complex": true,
    "sub_questions": [
        {"id": "q1", "text": "第一个子问题", "depends_on": [], "priority": 1},
        {"id": "q2", "text": "第二个子问题", "depends_on": ["q1"], "priority": 2}
    ],
    "reasoning": "拆解理由说明"
}

**注意**：
- 子问题数量控制在 2-5 个
- depends_on 引用前置子问题的 id
- 每个子问题应是独立的、可单独检索和回答的
- 优先保证检索可得答案的子问题排在前面"""

    # ============================================================
    # 核心方法
    # ============================================================

    async def execute(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None,
        stream: bool = False
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        执行问题拆解（兼容 BaseAgent 接口）

        Yields:
            {"type": "decomposition", "decomposition": QueryDecomposition}
        """
        decomposition = await self.decompose(task, context)
        yield {
            "type": "decomposition",
            "decomposition": decomposition,
            "agent_type": "planner",
        }

    async def decompose(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> QueryDecomposition:
        """
        拆解用户问题

        Args:
            query: 用户原始问题
            context: 上下文信息，可包含:
                - retrieval_results: 已有检索结果
                - retrieval_degraded: 是否触发检索降级
                - degradation_level: 降级级别
                - conversation_history: 对话历史

        Returns:
            QueryDecomposition 拆解结果
        """
        context = context or {}

        # ============================================================
        # 【本次开发新增】检测检索降级标记
        # ============================================================
        retrieval_degraded = context.get("retrieval_degraded", False)
        degradation_level = context.get("degradation_level", 0)
        retrieval_results = context.get("retrieval_results", [])

        # 快速判断：简单问题无需调用 LLM
        if self._is_trivially_simple(query):
            logger.info(f"Planner: 快速判断为简单问题，跳过 LLM 调用: '{query[:60]}...'")
            return QueryDecomposition(
                original_query=query,
                is_complex=False,
                reasoning="关键词匹配判定为简单问题，无需拆解",
            )

        # ============================================================
        # 【本次开发新增】构建拆解 Prompt（含检索状态上下文）
        # ============================================================
        degradation_note = ""
        if retrieval_degraded:
            degradation_note = (
                f"\n⚠️ 检索降级警告：当前知识库检索已触发 Level {degradation_level} 降级，"
                f"共获取 {len(retrieval_results)} 条结果。"
                f"如资料不足，请在 reasoning 中如实标注，不要强行拆解。"
            )

        decomposition_prompt = f"""请分析以下用户问题：

{query}{degradation_note}

请判断复杂度并按 JSON 格式返回。只返回 JSON，不要其他文字。"""

        # ============================================================
        # 调用 LLM 进行拆解
        # ============================================================
        try:
            llm_response = ""
            async for chunk in self._call_llm(
                prompt=self.merge_system_into_task_prompt(decomposition_prompt),
                stream=False,
            ):
                llm_response += chunk

            decomposition = self._parse_decomposition(llm_response, query)
            decomposition.degradation_detected = retrieval_degraded

            # 限制子问题数量
            if len(decomposition.sub_questions) > self.max_sub_questions:
                logger.warning(
                    f"Planner: 子问题数 {len(decomposition.sub_questions)} 超过上限 "
                    f"{self.max_sub_questions}，截断"
                )
                decomposition.sub_questions = decomposition.sub_questions[:self.max_sub_questions]

            logger.info(
                f"Planner: 拆解完成 — is_complex={decomposition.is_complex}, "
                f"sub_questions={len(decomposition.sub_questions)}, "
                f"degradation={decomposition.degradation_detected}"
            )
            return decomposition

        except Exception as e:
            logger.error(f"Planner: LLM 拆解失败: {e}，回退为简单模式", exc_info=True)
            return QueryDecomposition(
                original_query=query,
                is_complex=False,
                reasoning=f"LLM 调用失败，回退为简单模式: {str(e)}",
                degradation_detected=retrieval_degraded,
            )

    # ============================================================
    # 辅助方法
    # ============================================================

    def _is_trivially_simple(self, query: str) -> bool:
        """
        快速关键词匹配判断是否为简单问题（无需 LLM 调用）

        简单问题特征：
        - 不含复杂关键词（对比、分析、多步推理等）
        - 且满足以下之一：短问题（<15字）、以简单疑问词开头
        """
        text = query.strip()

        # 【优先级最高】包含复杂关键词 → 不是简单问题
        complex_keywords = [
            "对比", "区别", "比较", "差异", "优缺点", "优劣",
            "如何解决", "怎么处理", "怎么办", "多线程", "并行",
            "综合", "分析", "评估", "权衡", "影响", "关系",
            "步骤", "流程", "方案", "设计", "架构",
            "compare", "vs", "versus", "difference", "pros and cons",
        ]
        if any(kw in text.lower() for kw in complex_keywords):
            return False

        # 短问题 → 简单
        if len(text) < 15:
            return True

        # 以简单疑问词开头 → 简单
        simple_starters = ["什么是", "定义", "解释", "简述", "列举", "列出"]
        if any(text.startswith(s) for s in simple_starters):
            return True

        return False

    def _parse_decomposition(
        self, llm_response: str, original_query: str
    ) -> QueryDecomposition:
        """
        解析 LLM 返回的 JSON 为 QueryDecomposition
        """
        try:
            # 提取 JSON 块
            json_match = re.search(r'\{[\s\S]*\}', llm_response)
            payload = json_match.group(0) if json_match else llm_response
            parsed = json.loads(payload)

            is_complex = bool(parsed.get("is_complex", False))
            reasoning = str(parsed.get("reasoning", ""))

            sub_questions = []
            raw_subs = parsed.get("sub_questions", [])
            if isinstance(raw_subs, list):
                for sq in raw_subs:
                    if isinstance(sq, dict):
                        sub_questions.append(SubQuestion(
                            id=str(sq.get("id", f"q{len(sub_questions)+1}")),
                            text=str(sq.get("text", "")),
                            depends_on=list(sq.get("depends_on", [])) if isinstance(sq.get("depends_on"), list) else [],
                            priority=int(sq.get("priority", len(sub_questions) + 1)),
                        ))

            return QueryDecomposition(
                original_query=original_query,
                is_complex=is_complex,
                sub_questions=sub_questions,
                reasoning=reasoning,
            )

        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning(f"Planner: JSON 解析失败: {e}，回退为简单模式")
            return QueryDecomposition(
                original_query=original_query,
                is_complex=False,
                reasoning=f"JSON 解析失败，回退: {str(e)}",
            )
