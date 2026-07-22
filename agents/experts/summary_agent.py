"""总结专家Agent

【本次开发增强】v1.0.0-rag:
- 支持多子问题答案融合汇总
- 识别检索降级标记，无资料时不强行编造
- 标注未覆盖的问题
- 模型参数从环境变量 OLLAMA_SUMMARY_MODEL 读取
"""
import os
from typing import Dict, Any, Optional, AsyncGenerator, List
from agents.base.base_agent import BaseAgent
from utils.logger import logger


class SummaryAgent(BaseAgent):
    """总结专家 - 总结和归纳信息

    【本次开发增强】:
    - 汇总多子问题答案，标注未覆盖的问题
    - 检索降级标记识别：无资料时不编造
    - cross_validation: 跨子问题交叉校验一致性
    """

    def get_default_model(self) -> str:
        """获取默认模型名称"""
        return os.getenv("OLLAMA_SUMMARY_MODEL", "gpt-oss:20b")

    def get_prompt(self) -> str:
        """获取系统提示词"""
        return """你是总结专家，负责汇总多个子问题的答案并形成最终回复。

你的任务：
1. 按逻辑顺序整合所有子问题答案
2. 标注哪些问题已覆盖、哪些未充分回答
3. 识别检索降级标记，无相关资料时如实告知用户
4. 进行交叉校验：检查不同子问题答案之间的一致性

**核心原则**：
- 子问题答案之间如有矛盾，明确指出不一致之处
- 如果某子问题因检索资料不足无法回答，如实标注"未找到相关资料"
- 不要为填补空白而编造信息
- 引用具体的证据来源"""

    async def execute(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None,
        stream: bool = False
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """执行总结任务

        【本次开发增强】context 可包含:
        - sub_questions: Planner 拆解的子问题列表
        - other_results: 其他 Agent 的执行结果
        - degradation_detected: 是否检测到检索降级
        - uncovered_questions: 未被充分回答的子问题 ID 列表
        """
        try:
            context = context or {}
            other_results = context.get("other_results", [])
            sub_questions = context.get("sub_questions", [])
            degradation_detected = context.get("degradation_detected", False)

            # 收集证据ID
            evidence_ids = []
            for item in other_results:
                evidence_ids.extend(item.get("evidence_ids", []) or [])

            # ============================================================
            # 【本次开发新增】构建增强版总结 Prompt
            # ============================================================
            degradation_warning = ""
            if degradation_detected:
                degradation_warning = (
                    "\n⚠️ **检索降级警告**：本次查询触发了检索降级机制，"
                    "部分知识库内容可能不可用。如果以下专家回答中标注了"
                    "\"资料不足\"或\"未找到相关资料\"，请在最终回复中如实反映，不要编造。\n"
                )

            sub_question_summary = self._format_sub_questions(sub_questions)
            formatted_results = self._format_other_results(other_results)

            # 检测未覆盖的子问题
            uncovered = self._detect_uncovered(sub_questions, other_results)

            uncovered_warning = ""
            if uncovered:
                uncovered_warning = (
                    f"\n⚠️ **以下子问题未被充分覆盖**：{', '.join(uncovered)}\n"
                    f"请在总结中如实标注这些问题的回答状态。\n"
                )

            summary_prompt = f"""请汇总以下多智能体协作的研究结果：

原始问题：{task}
{degradation_warning}
{sub_question_summary}
{uncovered_warning}

各专家研究结果：
{formatted_results}

请提供结构化总结：

1. **核心结论**（整合所有子问题答案，形成连贯回答）
2. **分问题回答状态**（对每个子问题标注：✅已覆盖 / ⚠️部分覆盖 / ❌未找到资料）
3. **交叉校验**（检查子问题答案之间的一致性，标注矛盾点）
4. **证据溯源**（引用关键发现的证据来源）
5. **未解决问题**（如有）及后续建议"""

            result = ""
            async for chunk in self._call_llm(
                prompt=self.merge_system_into_task_prompt(summary_prompt),
                stream=stream
            ):
                result += chunk
                if stream:
                    yield {
                        "type": "chunk",
                        "content": chunk,
                        "agent_type": "summary"
                    }

            if result:
                yield {
                    "type": "complete",
                    "content": result,
                    "agent_type": "summary",
                    "evidence_ids": list(dict.fromkeys(evidence_ids)),
                    "claims": [{
                        "source_agent": "summary",
                        "content": result[:240],
                        "status": "synthesized",
                    }],
                    "confidence": self._estimate_confidence(degradation_detected, uncovered),
                    "uncovered_questions": uncovered,  # 【新增】
                    "degradation_detected": degradation_detected,  # 【新增】
                }

        except Exception as e:
            logger.error(f"SummaryAgent: 执行失败: {e}", exc_info=True)
            yield {
                "type": "error",
                "content": f"总结失败: {str(e)}",
                "agent_type": "summary"
            }

    # ============================================================
    # 【本次开发新增】辅助方法
    # ============================================================

    def _format_sub_questions(self, sub_questions: List) -> str:
        """格式化子问题列表"""
        if not sub_questions:
            return ""

        lines = ["**拆解的子问题**："]
        for sq in sub_questions:
            if hasattr(sq, 'id') and hasattr(sq, 'text'):
                deps = f" (依赖: {', '.join(sq.depends_on)})" if sq.depends_on else ""
                lines.append(f"  - [{sq.id}] {sq.text}{deps}")
            elif isinstance(sq, dict):
                deps = f" (依赖: {', '.join(sq.get('depends_on', []))})" if sq.get('depends_on') else ""
                lines.append(f"  - [{sq.get('id', '?')}] {sq.get('text', str(sq))}{deps}")
            else:
                lines.append(f"  - {str(sq)}")
        return "\n".join(lines)

    def _format_other_results(self, results: List[Dict[str, Any]]) -> str:
        """格式化其他Agent的结果"""
        if not results:
            return "暂无专家研究结果"

        formatted = []
        for result in results:
            agent_type = result.get("agent_type", "unknown")
            content = result.get("content", "")
            error_flag = "❌ 错误" if result.get("error") else ""
            degradation_flag = "⚠️ 资料不足" if result.get("degradation_detected") else ""

            flags = " ".join(filter(None, [error_flag, degradation_flag]))
            header = f"[{agent_type}] {flags}".strip()

            # 限制长度避免 token 超限
            truncated = content[:800] + "..." if len(content) > 800 else content
            formatted.append(f"### {header}\n{truncated}")

        return "\n\n".join(formatted)

    def _detect_uncovered(
        self,
        sub_questions: List,
        other_results: List[Dict[str, Any]]
    ) -> List[str]:
        """
        检测未被充分回答的子问题

        简单策略：检查 other_results 中是否有针对每个子问题的回答
        """
        if not sub_questions:
            return []

        # 提取所有已覆盖的子问题 ID（从 agent_tasks 或结果中推断）
        covered_texts = " ".join([
            r.get("content", "")[:200]
            for r in other_results
            if not r.get("error")
        ]).lower()

        uncovered = []
        for sq in sub_questions:
            sq_id = sq.id if hasattr(sq, 'id') else sq.get('id', '')
            sq_text = (sq.text if hasattr(sq, 'text') else sq.get('text', '')).lower()

            # 检查子问题的关键词是否在结果中出现
            keywords = sq_text.split()[:5]  # 取前5个词作为检查
            if not any(kw.lower() in covered_texts for kw in keywords if len(kw) > 2):
                uncovered.append(sq_id)

        return uncovered

    def _estimate_confidence(
        self,
        degradation_detected: bool,
        uncovered: List[str]
    ) -> float:
        """
        估算总结置信度

        - 正常情况: 0.85-0.95
        - 检索降级: 降低到 0.65-0.75
        - 有未覆盖问题: 额外降低
        """
        base = 0.90
        if degradation_detected:
            base -= 0.15
        if uncovered:
            base -= min(0.15, len(uncovered) * 0.05)
        return max(0.40, base)
