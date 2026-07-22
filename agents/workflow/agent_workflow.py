"""Agent工作流编排 - 使用LangChain编排并行工作流

【本次开发增强】v1.0.0-rag:
- 四角色流水线: Planner → Coordinator → Expert → Summary
- 简单问题跳过拆解和调度，直接交给 Expert
- Planner/Coordinator/Summary 模型参数从环境变量读取
"""
from typing import Dict, Any, Optional, List, AsyncGenerator
import asyncio
import time
import uuid
import os
from utils.logger import logger

from agents.coordinator.coordinator_agent import CoordinatorAgent
from agents.experts.document_retrieval_agent import DocumentRetrievalAgent
from agents.experts.formula_analysis_agent import FormulaAnalysisAgent
from agents.experts.code_analysis_agent import CodeAnalysisAgent
from agents.experts.concept_explanation_agent import ConceptExplanationAgent
from agents.experts.example_generation_agent import ExampleGenerationAgent
from agents.experts.summary_agent import SummaryAgent
from agents.experts.exercise_agent import ExerciseAgent
from agents.experts.scientific_coding_agent import ScientificCodingAgent
from agents.experts.critic_agent import CriticAgent
from agents.experts.argument_analysis_agent import ArgumentAnalysisAgent

# ============================================================
# 【本次开发新增】Planner Agent 导入
# ============================================================
try:
    from agents.planner.planner_agent import PlannerAgent, QueryDecomposition, SubQuestion
    _PLANNER_AVAILABLE = True
except ImportError:
    _PLANNER_AVAILABLE = False
    PlannerAgent = None       # type: ignore
    QueryDecomposition = None  # type: ignore
    SubQuestion = None        # type: ignore


async def get_agent_config(agent_type: str) -> Dict[str, Optional[str]]:
    """从数据库获取 Agent 配置（兼容旧调用：含模型与提示覆盖）。"""
    from services.agent_settings import get_agent_config_from_db

    cfg = await get_agent_config_from_db(agent_type)
    return {
        "inference_model": cfg.get("inference_model"),
        "embedding_model": cfg.get("embedding_model"),
        "system_prompt": cfg.get("system_prompt"),
        "enabled": cfg.get("enabled", True),
    }


class AgentWorkflow:
    """Agent工作流编排器 - 管理多Agent协作"""
    
    # Agent类型映射
    AGENT_MAP = {
        "document_retrieval": DocumentRetrievalAgent,
        "formula_analysis": FormulaAnalysisAgent,
        "code_analysis": CodeAnalysisAgent,
        "concept_explanation": ConceptExplanationAgent,
        "example_generation": ExampleGenerationAgent,
        "summary": SummaryAgent,
        "exercise": ExerciseAgent,
        "scientific_coding": ScientificCodingAgent,
        "critic": CriticAgent,
        "argument_analysis": ArgumentAnalysisAgent,
    }
    
    def __init__(self):
        """初始化工作流编排器"""
        # Coordinator将在execute_workflow中初始化（需要异步加载配置）
        self.coordinator = None
        self.planner = None          # 【本次开发新增】Planner 实例
        self.expert_agents = {}      # 专家Agent实例缓存
        self._agent_configs_cache = {}  # Agent配置缓存
        self._enabled_expert_types: List[str] = []
        self._planner_initialized = False  # 【新增】

    async def _init_planner(self, generation_config: Optional[Dict[str, Any]] = None):
        """【本次开发新增】初始化 Planner Agent"""
        if self.planner is not None and self._planner_initialized:
            return

        model_name = None
        if generation_config:
            model_name = generation_config.get("llm_model")

        if not model_name:
            # 从环境变量读取 Planner 专用模型
            model_name = os.getenv("PLANNER_MODEL", None)

        try:
            if _PLANNER_AVAILABLE:
                self.planner = PlannerAgent(model_name=model_name)
                self._planner_initialized = True
                logger.info(f"AgentWorkflow: Planner 初始化完成 — 模型: {self.planner.model_name}")
            else:
                logger.warning("AgentWorkflow: PlannerAgent 不可用，跳过问题拆解阶段")
                self.planner = None
                self._planner_initialized = True
        except Exception as e:
            logger.warning(f"AgentWorkflow: Planner 初始化失败: {e}，将跳过问题拆解")
            self.planner = None
            self._planner_initialized = True
    
    async def _init_coordinator(self, generation_config: Optional[Dict[str, Any]] = None):
        """初始化协调型Agent（异步加载配置）"""
        if self.coordinator is None:
            from services.agent_settings import list_enabled_expert_types

            model_name = None
            if generation_config:
                model_name = generation_config.get("llm_model")

            if not model_name:
                config = await get_agent_config("coordinator")
                model_name = config.get("inference_model")

            enabled = await list_enabled_expert_types()
            if not enabled:
                logger.warning("所有专家子智能体均被禁用，回退为启用全部专家类型")
                enabled = list(self.AGENT_MAP.keys())
            self._enabled_expert_types = enabled

            coord_cfg = await get_agent_config("coordinator")
            prompt_ov = coord_cfg.get("system_prompt")

            self.coordinator = CoordinatorAgent(
                model_name=model_name,
                system_prompt_override=prompt_ov if prompt_ov else None,
                available_expert_types=enabled,
            )
    
    async def _get_expert_agent(self, agent_type: str, generation_config: Optional[Dict[str, Any]] = None):
        """获取专家Agent实例（延迟初始化，异步加载配置）"""
        if agent_type not in self.expert_agents:
            agent_class = self.AGENT_MAP.get(agent_type)
            if agent_class:
                model_name = None
                if generation_config:
                    model_name = generation_config.get("llm_model")

                if not model_name:
                    if agent_type not in self._agent_configs_cache:
                        self._agent_configs_cache[agent_type] = await get_agent_config(agent_type)

                    config = self._agent_configs_cache[agent_type]
                    model_name = config.get("inference_model")

                if agent_type not in self._agent_configs_cache:
                    self._agent_configs_cache[agent_type] = await get_agent_config(agent_type)
                cfg_full = self._agent_configs_cache[agent_type]
                prompt_ov = cfg_full.get("system_prompt")

                self.expert_agents[agent_type] = agent_class(
                    model_name=model_name,
                    system_prompt_override=prompt_ov if prompt_ov else None,
                )
            else:
                logger.warning(f"未知的Agent类型: {agent_type}")
                return None
        return self.expert_agents.get(agent_type)
    
    async def execute_workflow(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        enabled_agents: Optional[List[str]] = None,
        stream: bool = False
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        执行多Agent协作工作流
        
        Args:
            query: 用户问题
            context: 上下文信息
            enabled_agents: 启用的专家Agent列表（如果为None则使用所有Agent）
            stream: 是否流式输出
        
        Yields:
            包含Agent结果和状态的字典
        """
        try:
            # 0. 初始化 Planner + Coordinator（异步加载配置）
            generation_config = context.get("generation_config") if context else None
            await self._init_planner(generation_config)
            await self._init_coordinator(generation_config)

            run_id = str(uuid.uuid4())

            # ============================================================
            # 【本次开发新增】Phase 1: Planner — 问题拆解
            # ============================================================
            decomposition = None
            degradation_detected = context.get("degradation_detected", False) if context else False

            if self.planner is not None:
                logger.info(f"AgentWorkflow Phase 1/4 [planning]: Planner 开始拆解 — {query[:50]}...")

                if stream:
                    yield {
                        "type": "phase_change",
                        "run_id": run_id,
                        "phase": "planning",
                        "progress_pct": 5,
                        "status": "running",
                        "message": "Planner 正在分析问题复杂度...",
                    }

                try:
                    planner_context = {
                        "retrieval_degraded": degradation_detected,
                        "degradation_level": context.get("degradation_level", 0) if context else 0,
                        "retrieval_results": context.get("retrieval_results", []) if context else [],
                    }
                    decomposition = await self.planner.decompose(query, planner_context)

                    if stream:
                        yield {
                            "type": "phase_change",
                            "run_id": run_id,
                            "phase": "planning",
                            "progress_pct": 10,
                            "status": "completed",
                            "message": f"问题拆解完成: {'复杂' if decomposition.is_complex else '简单'}问题",
                            "decomposition": {
                                "is_complex": decomposition.is_complex,
                                "sub_questions_count": len(decomposition.sub_questions),
                                "reasoning": decomposition.reasoning,
                                "degradation_detected": decomposition.degradation_detected,
                            },
                        }
                except Exception as e:
                    logger.warning(f"Planner 拆解失败: {e}，回退为简单模式")
                    decomposition = QueryDecomposition(
                        original_query=query,
                        is_complex=False,
                        reasoning=f"Planner 失败: {str(e)}"
                    )

                # ============================================================
                # 【本次开发新增】简单问题快速通道：跳过 Coordinator，直接 Expert
                # ============================================================
                if decomposition and not decomposition.is_complex:
                    logger.info(f"AgentWorkflow: 简单问题，跳过 Coordinator/多Agent 调度，直接回答")

                    if stream:
                        yield {
                            "type": "phase_change",
                            "run_id": run_id,
                            "phase": "executing",
                            "progress_pct": 15,
                            "status": "running",
                            "message": "简单问题：直接调用 Expert 回答...",
                        }

                    # 直接用概念解释或文档检索 Agent 回答
                    simple_agent_type = "concept_explanation"
                    try:
                        agent = await self._get_expert_agent(simple_agent_type, generation_config)
                        if agent:
                            ctx = dict(context or {})
                            ctx["query"] = query
                            ctx["run_id"] = run_id
                            ctx["degradation_detected"] = degradation_detected

                            agent_result = await self._execute_expert_agent(
                                agent, simple_agent_type, query, ctx, stream=False
                            )

                            if stream:
                                yield {
                                    "type": "agent_status",
                                    "run_id": run_id,
                                    "agent_type": simple_agent_type,
                                    "status": "completed" if not agent_result.get("error") else "error",
                                    "progress": 100,
                                }
                                if not agent_result.get("error"):
                                    yield {
                                        "type": "agent_result",
                                        "run_id": run_id,
                                        "agent_type": simple_agent_type,
                                        "content": agent_result.get("content", ""),
                                        "sources": agent_result.get("sources", []),
                                        "evidence": agent_result.get("evidence", []),
                                        "confidence": agent_result.get("confidence", 0.5),
                                    }

                            yield {
                                "type": "complete",
                                "run_id": run_id,
                                "agent_results": [agent_result],
                                "selected_agents": [simple_agent_type],
                                "is_simple_query": True,
                                "decomposition": {
                                    "is_complex": False,
                                    "reasoning": decomposition.reasoning,
                                },
                                "total_agents": 1,
                                "successful_agents": 1 if not agent_result.get("error") else 0,
                            }
                            return
                    except Exception as e:
                        logger.error(f"简单问题直接回答失败: {e}，回退到正常流程", exc_info=True)

            # ============================================================
            # Phase 2: Coordinator — 任务调度（复杂问题）
            # ============================================================
            if stream:
                yield {
                    "type": "phase_change",
                    "run_id": run_id,
                    "phase": "coordinating",
                    "progress_pct": 15,
                    "status": "running",
                    "message": "Coordinator 正在调度专家Agent...",
                }
            
            # 1. 协调Agent规划任务
            logger.info(f"AgentWorkflow Phase 2/4 [coordinating]: Coordinator 开始调度 — {query[:50]}...")

            planning_context = context or {}
            planning_context["query"] = query

            # ============================================================
            # 【本次开发新增】传入 Planner 拆解结果给 Coordinator
            # ============================================================
            if decomposition and decomposition.is_complex:
                planning_context["sub_questions"] = [
                    {"id": sq.id, "text": sq.text, "depends_on": sq.depends_on, "priority": sq.priority}
                    for sq in decomposition.sub_questions
                ]
                planning_context["planner_reasoning"] = decomposition.reasoning
                planning_context["degradation_detected"] = decomposition.degradation_detected

            selected_agents_from_coordinator = None
            agent_tasks = {}
            dependencies = {}
            parallel_groups = []
            planning_reasoning = ""
            run_id = run_id  # 使用已生成的 run_id
            
            async for planning_result in self.coordinator.execute(
                task=query,
                context=planning_context,
                stream=False
            ):
                if planning_result.get("type") == "planning":
                    # 获取协调型Agent选择的Agent列表
                    selected_agents_from_coordinator = planning_result.get("selected_agents")
                    agent_tasks = planning_result.get("agent_tasks", {})
                    dependencies = planning_result.get("dependencies", {}) or {}
                    parallel_groups = planning_result.get("parallel_groups", []) or []
                    planning_reasoning = planning_result.get("reasoning", "")
                    
                    yield {
                        "type": "planning",
                        "run_id": run_id,
                        "content": planning_result.get("content", ""),
                        "agent_type": "coordinator",
                        "selected_agents": selected_agents_from_coordinator,
                        "agent_tasks": agent_tasks,
                        "dependencies": dependencies,
                        "parallel_groups": parallel_groups,
                        "reasoning": planning_reasoning
                    }
                    
                    # 发送所有Agent的初始状态（仅当前未被禁用的专家池）
                    if stream and selected_agents_from_coordinator:
                        pool = self._enabled_expert_types or list(self.AGENT_MAP.keys())
                        all_agent_types = pool
                        for agent_type in all_agent_types:
                            if agent_type in selected_agents_from_coordinator:
                                # 被选中的Agent，状态为pending（等待执行）
                                yield {
                                    "type": "agent_status",
                                    "run_id": run_id,
                                    "agent_type": agent_type,
                                    "status": "pending",
                                    "reason": "等待执行"
                                }
                            else:
                                # 未被选中的Agent，状态为skipped
                                yield {
                                    "type": "agent_status",
                                    "run_id": run_id,
                                    "agent_type": agent_type,
                                    "status": "skipped",
                                    "reason": planning_reasoning or "协调型Agent未选择此Agent"
                                }
            
            # 2. 确定要执行的专家Agent
            if enabled_agents:
                # 如果手动指定了Agent，使用指定的
                agent_types = enabled_agents
                logger.info(f"AgentWorkflow: 使用手动指定的Agent列表: {agent_types}")
            elif selected_agents_from_coordinator:
                # 使用协调型Agent选择的Agent列表
                agent_types = selected_agents_from_coordinator
                logger.info(f"AgentWorkflow: 协调型Agent选择了 {len(agent_types)} 个Agent: {agent_types}")
                logger.info(f"AgentWorkflow: 选择理由: {planning_reasoning}")
            else:
                # 后备方案：使用当前启用的全部专家
                agent_types = list(self._enabled_expert_types) if self._enabled_expert_types else list(self.AGENT_MAP.keys())
                logger.warning(f"AgentWorkflow: 协调型Agent未返回选择结果，使用启用中的专家: {agent_types}")
            
            # 验证Agent类型有效性且未被禁用
            valid_agent_types = set(self.AGENT_MAP.keys())
            allowed = set(self._enabled_expert_types or list(self.AGENT_MAP.keys()))
            agent_types = [a for a in agent_types if a in valid_agent_types and a in allowed]
            
            if not agent_types:
                logger.warning("AgentWorkflow: 没有有效的Agent类型，使用默认Agent")
                agent_types = ["concept_explanation"]

            dependencies = self._sanitize_dependencies(dependencies, agent_types)
            execution_groups = self._build_execution_groups(agent_types, dependencies, parallel_groups)
            
            logger.info(f"AgentWorkflow: 将执行 {len(agent_types)} 个专家Agent: {agent_types}")
            
            # ============================================================
            # Phase 3: Expert 执行（复杂问题）
            # ============================================================
            if stream:
                yield {
                    "type": "phase_change",
                    "run_id": run_id,
                    "phase": "executing",
                    "progress_pct": 25,
                    "status": "running",
                    "message": f"正在执行 {len(agent_types)} 个专家Agent...",
                }

            # 3. 顺序执行专家Agent（以便前端可以实时显示进度）
            expert_context = context or {}
            expert_context["query"] = query
            # 将Agent任务描述添加到上下文中
            if agent_tasks:
                expert_context["agent_tasks"] = agent_tasks
            expert_context["run_id"] = run_id
            expert_context["dependencies"] = dependencies

            # ============================================================
            # 【本次开发新增】传递 Planner 拆解结果 + 检索降级标记
            # ============================================================
            if decomposition:
                expert_context["sub_questions"] = [
                    {"id": sq.id, "text": sq.text, "depends_on": sq.depends_on, "priority": sq.priority}
                    for sq in decomposition.sub_questions
                ]
                expert_context["degradation_detected"] = decomposition.degradation_detected
            
            agent_results = []
            
            # 注意：Agent的初始状态已经在planning事件中发送了
            # 这里只需要确保第一个Agent开始执行
            
            for group in execution_groups:
                group = [agent_type for agent_type in group if agent_type in agent_types]
                if not group:
                    continue

                if len(group) > 1:
                    if stream:
                        for agent_type in group:
                            yield {
                                "type": "agent_status",
                                "run_id": run_id,
                                "agent_type": agent_type,
                                "status": "running",
                                "current_step": "并行执行中...",
                                "progress": 0,
                                "started_at": int(time.time() * 1000),
                                "dependencies": dependencies.get(agent_type, []),
                            }

                    async def _run_parallel(agent_type: str) -> Dict[str, Any]:
                        agent = await self._get_expert_agent(agent_type, generation_config)
                        if not agent:
                            return {
                                "agent_type": agent_type,
                                "content": "Agent未找到",
                                "error": True,
                            }
                        ctx = dict(expert_context)
                        ctx["other_results"] = list(agent_results)
                        ctx["agent_task"] = agent_tasks.get(agent_type, query)
                        return await self._execute_expert_agent(
                            agent,
                            agent_type,
                            agent_tasks.get(agent_type, query),
                            ctx,
                            stream=False,
                        )

                    group_results = await asyncio.gather(*[_run_parallel(agent_type) for agent_type in group])
                    for result in group_results:
                        agent_results.append(result)
                        if stream:
                            status = "error" if result.get("error") else "completed"
                            yield {
                                "type": "agent_status",
                                "run_id": run_id,
                                "agent_type": result.get("agent_type"),
                                "status": status,
                                "progress": 100 if not result.get("error") else 0,
                                "completed_at": int(time.time() * 1000),
                                "details": result.get("content") if result.get("error") else None,
                                "dependencies": dependencies.get(result.get("agent_type"), []),
                            }
                            if not result.get("error"):
                                yield {
                                    "type": "agent_result",
                                    "run_id": run_id,
                                    "agent_type": result.get("agent_type"),
                                    "content": result.get("content", ""),
                                    "sources": result.get("sources", []),
                                    "evidence": result.get("evidence", []),
                                    "evidence_ids": result.get("evidence_ids", []),
                                    "claims": result.get("claims", []),
                                    "open_questions": result.get("open_questions", []),
                                    "confidence": result.get("confidence", 0.5),
                                    "dependencies": dependencies.get(result.get("agent_type"), []),
                                }
                    continue

                agent_type = group[0]
                if stream:
                    yield {
                        "type": "agent_status",
                        "run_id": run_id,
                        "agent_type": agent_type,
                        "status": "running",
                        "current_step": "开始工作...",
                        "progress": 0,
                        "started_at": int(time.time() * 1000),
                        "dependencies": dependencies.get(agent_type, []),
                    }

                try:
                    agent = await self._get_expert_agent(agent_type, generation_config)
                    if not agent:
                        logger.warning(f"AgentWorkflow: {agent_type} 未找到，跳过")
                        if stream:
                            yield {
                                "type": "agent_status",
                                "run_id": run_id,
                                "agent_type": agent_type,
                                "status": "error",
                                "details": "Agent未找到",
                            }
                        continue

                    result_content = ""
                    sources = []
                    evidence = []
                    evidence_ids = []
                    claims = []
                    open_questions = []
                    confidence = 0.5
                    progress = 0
                    ctx = dict(expert_context)
                    ctx["other_results"] = list(agent_results)
                    ctx["agent_task"] = agent_tasks.get(agent_type, query)
                    task_for_agent = agent_tasks.get(agent_type, query)

                    async for result in agent.execute(task=task_for_agent, context=ctx, stream=stream):
                        if result.get("type") == "complete":
                            result_content = result.get("content", "")
                            sources = result.get("sources", [])
                            evidence = result.get("evidence", [])
                            evidence_ids = result.get("evidence_ids", [])
                            claims = result.get("claims", [])
                            open_questions = result.get("open_questions", [])
                            confidence = result.get("confidence", 0.5)
                            progress = 100

                            if stream:
                                yield {
                                    "type": "agent_status",
                                    "run_id": run_id,
                                    "agent_type": agent_type,
                                    "status": "completed",
                                    "progress": 100,
                                    "completed_at": int(time.time() * 1000),
                                    "dependencies": dependencies.get(agent_type, []),
                                }

                                yield {
                                    "type": "agent_result",
                                    "run_id": run_id,
                                    "agent_type": agent_type,
                                    "content": result_content,
                                    "sources": sources,
                                    "evidence": evidence,
                                    "evidence_ids": evidence_ids,
                                    "claims": claims,
                                    "open_questions": open_questions,
                                    "confidence": confidence,
                                    "dependencies": dependencies.get(agent_type, []),
                                }
                        elif result.get("type") == "chunk" and stream:
                            result_content += result.get("content", "")
                            progress = min(progress + 2, 95)
                            yield {
                                "type": "agent_status",
                                "run_id": run_id,
                                "agent_type": agent_type,
                                "status": "running",
                                "current_step": result.get("current_step", "正在生成内容..."),
                                "progress": progress,
                                "dependencies": dependencies.get(agent_type, []),
                            }
                        elif result.get("type") == "status" and stream:
                            yield {
                                "type": "agent_status",
                                "run_id": run_id,
                                "agent_type": agent_type,
                                "status": result.get("status", "running"),
                                "current_step": result.get("current_step"),
                                "progress": result.get("progress", progress),
                                "details": result.get("details"),
                                "dependencies": dependencies.get(agent_type, []),
                            }

                    agent_results.append({
                        "agent_type": agent_type,
                        "content": result_content,
                        "sources": sources,
                        "evidence": evidence,
                        "evidence_ids": evidence_ids,
                        "claims": claims,
                        "open_questions": open_questions,
                        "confidence": confidence,
                        "error": False
                    })

                except Exception as e:
                    logger.error(f"AgentWorkflow: {agent_type} 执行失败: {e}", exc_info=True)
                    error_msg = f"执行失败: {str(e)}"
                    agent_results.append({
                        "agent_type": agent_type,
                        "content": error_msg,
                        "error": True
                    })
                    if stream:
                        yield {
                            "type": "agent_status",
                            "run_id": run_id,
                            "agent_type": agent_type,
                            "status": "error",
                            "details": error_msg,
                            "dependencies": dependencies.get(agent_type, []),
                        }
            
            # ============================================================
            # Phase 4: Summary — 结果融合（复杂问题）
            # ============================================================
            if stream:
                yield {
                    "type": "phase_change",
                    "run_id": run_id,
                    "phase": "summarizing",
                    "progress_pct": 85,
                    "status": "running",
                    "message": "正在汇总专家结果...",
                }

            # 5. 返回所有结果
            # 【本次开发增强】附加 Planner 拆解信息 + 未覆盖问题检测
            uncovered = []
            if decomposition and decomposition.sub_questions:
                all_content = " ".join([
                    r.get("content", "")[:300]
                    for r in agent_results
                    if not r.get("error")
                ]).lower()
                for sq in decomposition.sub_questions:
                    sq_text = sq.text.lower()
                    keywords = sq_text.split()[:5]
                    if not any(kw.lower() in all_content for kw in keywords if len(kw) > 2):
                        uncovered.append(sq.id)

            yield {
                "type": "complete",
                "run_id": run_id,
                "agent_results": agent_results,
                "selected_agents": agent_types,
                "dependencies": dependencies,
                "parallel_groups": execution_groups,
                "artifact": {
                    "query": query,
                    "agent_results": agent_results,
                    "dependencies": dependencies,
                    "parallel_groups": execution_groups,
                    "decomposition": {
                        "is_complex": decomposition.is_complex if decomposition else False,
                        "sub_questions": [
                            {"id": sq.id, "text": sq.text}
                            for sq in (decomposition.sub_questions if decomposition else [])
                        ],
                        "reasoning": decomposition.reasoning if decomposition else "",
                    } if decomposition else None,
                    "uncovered_questions": uncovered,  # 【新增】
                },
                "total_agents": len(agent_types),
                "successful_agents": len([r for r in agent_results if not r.get("error")]),
                "uncovered_questions": uncovered,  # 【新增】
                "degradation_detected": decomposition.degradation_detected if decomposition else False,  # 【新增】
                "phases": ["planning", "coordinating", "executing", "summarizing"],  # 【新增】
            }
        
        except Exception as e:
            logger.error(f"AgentWorkflow: 工作流执行失败: {e}", exc_info=True)
            yield {
                "type": "error",
                "content": f"工作流执行失败: {str(e)}"
            }
    
    async def _execute_expert_agent(
        self,
        agent,
        agent_type: str,
        task: str,
        context: Dict[str, Any],
        stream: bool = False
    ) -> Dict[str, Any]:
        """
        执行单个专家Agent任务
        
        Args:
            agent: Agent实例
            agent_type: Agent类型
            task: 任务描述
            context: 上下文信息
            stream: 是否流式输出
        
        Returns:
            Agent执行结果
        """
        try:
            result_content = ""
            sources = []
            evidence = []
            evidence_ids = []
            claims = []
            open_questions = []
            confidence = 0.5
            
            async for result in agent.execute(task=task, context=context, stream=stream):
                if result.get("type") == "complete":
                    result_content = result.get("content", "")
                    sources = result.get("sources", [])
                    evidence = result.get("evidence", [])
                    evidence_ids = result.get("evidence_ids", [])
                    claims = result.get("claims", [])
                    open_questions = result.get("open_questions", [])
                    confidence = result.get("confidence", 0.5)
                elif result.get("type") == "chunk" and stream:
                    result_content += result.get("content", "")
            
            return {
                "agent_type": agent_type,
                "content": result_content,
                "sources": sources,
                "evidence": evidence,
                "evidence_ids": evidence_ids,
                "claims": claims,
                "open_questions": open_questions,
                "confidence": confidence,
                "error": False
            }
        
        except Exception as e:
            logger.error(f"执行 {agent_type} Agent失败: {e}", exc_info=True)
            return {
                "agent_type": agent_type,
                "content": f"执行失败: {str(e)}",
                "error": True
            }

    def _sanitize_dependencies(self, dependencies: Dict[str, List[str]], agent_types: List[str]) -> Dict[str, List[str]]:
        allowed = set(agent_types)
        clean: Dict[str, List[str]] = {}
        for agent_type, deps in (dependencies or {}).items():
            if agent_type not in allowed:
                continue
            clean[agent_type] = [dep for dep in deps if dep in allowed and dep != agent_type]
        if "critic" in allowed and "critic" not in clean:
            clean["critic"] = [a for a in agent_types if a not in {"critic", "summary"}]
        if "summary" in allowed and "summary" not in clean:
            clean["summary"] = [a for a in agent_types if a != "summary"]
        return clean

    def _build_execution_groups(
        self,
        agent_types: List[str],
        dependencies: Dict[str, List[str]],
        parallel_groups: Optional[List[List[str]]] = None,
    ) -> List[List[str]]:
        pending = list(agent_types)
        completed = set()
        groups: List[List[str]] = []

        # Prefer retrieval as the first evidence-producing step whenever selected.
        if "document_retrieval" in pending:
            groups.append(["document_retrieval"])
            pending.remove("document_retrieval")
            completed.add("document_retrieval")

        while pending:
            ready = [
                agent_type
                for agent_type in pending
                if all(dep in completed for dep in dependencies.get(agent_type, []))
            ]
            if not ready:
                # Break dependency cycles gracefully by advancing one agent.
                ready = [pending[0]]

            # Keep synthesis-style agents late even if a planner forgets dependencies.
            if len(ready) > 1:
                ready = [a for a in ready if a not in {"critic", "summary"}] or ready

            groups.append(ready)
            for agent_type in ready:
                if agent_type in pending:
                    pending.remove(agent_type)
                completed.add(agent_type)

        return groups
