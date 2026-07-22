"""
多Agent协作 SSE 流式问答接口

====================================================================
【本次开发新增】agent-rag-system SSE 流式接口
封装 /api/v1/chat 端点，对接 Planner→Coordinator→Expert→Summary 四角色流水线。

SSE 事件类型：
  planner_start      — Planner 开始拆解问题
  planner_complete   — 拆解完成（含子问题列表 + 复杂度判断）
  retrieval_progress — 检索进度（含命中数 + 降级标记）
  expert_thinking    — Expert Agent 思考/输出 tokens
  expert_result      — 单个 Expert 完成
  summary            — Summary 汇总开始 + tokens
  done               — 最终完成（含全部结果 + 未覆盖问题）

环境变量：
  AGENT_COLLABORATION_ENABLED — 是否启用多Agent协作（默认 1）
====================================================================
"""

from __future__ import annotations

import json
import os
import time
import asyncio
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, HTTPException, Request, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from database.mongodb import mongodb, require_mongodb
from utils.logger import logger

router = APIRouter()


# ============================================================
# 请求/响应模型
# ============================================================

class MultiAgentChatRequest(BaseModel):
    """多Agent协作对话请求"""
    query: str
    conversation_id: Optional[str] = None
    knowledge_space_ids: Optional[List[str]] = None
    assistant_id: Optional[str] = None
    mode: str = "auto"  # "auto"=自动判断 | "fast"=强制简单 | "deep"=强制深度研究
    generation_config: Optional[Dict[str, Any]] = None
    history: Optional[List[Dict[str, str]]] = None  # 对话历史 [{"role":"user","content":"..."}, ...]


class MultiAgentEvent:
    """SSE 事件工厂 — 统一事件格式"""

    @staticmethod
    def _format(data: Dict[str, Any]) -> str:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    @classmethod
    def planner_start(cls, run_id: str, message: str = "Planner 开始分析问题...") -> str:
        return cls._format({
            "event": "planner_start",
            "run_id": run_id,
            "timestamp": int(time.time() * 1000),
            "message": message,
        })

    @classmethod
    def planner_complete(
        cls,
        run_id: str,
        is_complex: bool,
        sub_questions: List[Dict],
        reasoning: str = "",
    ) -> str:
        return cls._format({
            "event": "planner_complete",
            "run_id": run_id,
            "timestamp": int(time.time() * 1000),
            "is_complex": is_complex,
            "sub_questions": sub_questions,
            "reasoning": reasoning,
            "message": f"问题拆解完成: {'复杂' if is_complex else '简单'}问题, {len(sub_questions)} 个子问题",
        })

    @classmethod
    def retrieval_progress(
        cls,
        run_id: str,
        status: str,
        results_count: int = 0,
        degradation: bool = False,
        degradation_level: int = 0,
        message: str = "",
    ) -> str:
        return cls._format({
            "event": "retrieval_progress",
            "run_id": run_id,
            "timestamp": int(time.time() * 1000),
            "status": status,  # "searching" | "completed" | "degraded"
            "results_count": results_count,
            "degradation": degradation,
            "degradation_level": degradation_level,
            "message": message or f"检索{'降级' if degradation else '完成'}: {results_count} 条结果",
        })

    @classmethod
    def expert_thinking(
        cls,
        run_id: str,
        agent_type: str,
        content: str = "",
        status: str = "thinking",
        progress: int = 0,
    ) -> str:
        return cls._format({
            "event": "expert_thinking",
            "run_id": run_id,
            "timestamp": int(time.time() * 1000),
            "agent_type": agent_type,
            "content": content,
            "status": status,  # "thinking" | "completed" | "error"
            "progress": progress,
        })

    @classmethod
    def expert_result(
        cls,
        run_id: str,
        agent_type: str,
        content: str = "",
        sources: List[Dict] = None,
        confidence: float = 0.5,
        degradation_detected: bool = False,
    ) -> str:
        return cls._format({
            "event": "expert_result",
            "run_id": run_id,
            "timestamp": int(time.time() * 1000),
            "agent_type": agent_type,
            "content": content[:500] if content else "",  # 截断防止过大
            "sources": sources or [],
            "confidence": confidence,
            "degradation_detected": degradation_detected,
        })

    @classmethod
    def summary(
        cls,
        run_id: str,
        content: str = "",
        status: str = "generating",
    ) -> str:
        return cls._format({
            "event": "summary",
            "run_id": run_id,
            "timestamp": int(time.time() * 1000),
            "content": content,
            "status": status,  # "generating" | "completed"
        })

    @classmethod
    def done(
        cls,
        run_id: str,
        answer: str = "",
        sources: List[Dict] = None,
        phases: List[str] = None,
        uncovered: List[str] = None,
        total_latency_ms: float = 0.0,
    ) -> str:
        return cls._format({
            "event": "done",
            "run_id": run_id,
            "timestamp": int(time.time() * 1000),
            "answer": answer,
            "sources": sources or [],
            "phases": phases or [],
            "uncovered_questions": uncovered or [],
            "total_latency_ms": round(total_latency_ms, 0),
        })

    @classmethod
    def error(cls, run_id: str, message: str) -> str:
        return cls._format({
            "event": "error",
            "run_id": run_id,
            "timestamp": int(time.time() * 1000),
            "message": message,
        })


# ============================================================
# SSE 端点
# ============================================================

@router.post(
    "/",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "多Agent协作 SSE 流式事件",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def multi_agent_chat(
    chat_request: MultiAgentChatRequest,
    http_request: Request,
    _: None = Depends(require_mongodb),
) -> StreamingResponse:
    """
    多Agent协作流式问答

    SSE 事件序列：
    1. planner_start → planner_complete
    2. retrieval_progress (多次)
    3. expert_thinking (多次, 每个Expert)
    4. expert_result (每个Expert完成后)
    5. summary (生成中 + 完成)
    6. done (最终结果)

    支持：
    - 对话历史入参（history 字段）
    - 检索降级标记全链路传递
    - 客户端断开自动停止
    """
    t0 = time.time()
    query = chat_request.query
    logger.info(f"多Agent对话请求: {query[:80]}...")

    # 检查是否启用多Agent协作
    collab_enabled = os.getenv("AGENT_COLLABORATION_ENABLED", "1").strip().lower() in (
        "1", "true", "yes", "y", "on"
    )

    try:
        # ============================================================
        # 加载对话历史
        # ============================================================
        conversation_history = list(chat_request.history or [])

        if chat_request.conversation_id and not conversation_history:
            try:
                collection = mongodb.get_collection("conversations")
                doc = await collection.find_one({"_id": chat_request.conversation_id})
                if doc:
                    messages = doc.get("messages", [])
                    conversation_history = [
                        {"role": msg.get("role"), "content": msg.get("content")}
                        for msg in messages[-10:]
                    ]
            except Exception as e:
                logger.warning(f"加载对话历史失败: {e}")

        # ============================================================
        # 【本次开发新增】检查检索降级状态
        # ============================================================
        degradation_detected = False
        degradation_level = 0
        retrieval_results = []

        # 如果启用了 RAG，先执行一次检索探测
        if chat_request.knowledge_space_ids:
            try:
                from services.rag_service import rag_service

                retrieval_results = await rag_service.retrieve_context(
                    query=query,
                    knowledge_space_ids=chat_request.knowledge_space_ids[:3],
                )
                # 检查是否触发了降级标记
                for r in retrieval_results:
                    if isinstance(r, dict) and r.get("degradation_triggered"):
                        degradation_detected = True
                        degradation_level = max(
                            degradation_level,
                            r.get("degradation_level", 0)
                        )
            except Exception as e:
                logger.warning(f"检索探测失败: {e}")

        # ============================================================
        # 构建上下文
        # ============================================================
        context = {
            "assistant_id": chat_request.assistant_id,
            "knowledge_space_ids": chat_request.knowledge_space_ids,
            "conversation_id": chat_request.conversation_id,
            "conversation_history": conversation_history,
            "generation_config": chat_request.generation_config,
            "degradation_detected": degradation_detected,
            "degradation_level": degradation_level,
            "retrieval_results": retrieval_results,
        }

        # ============================================================
        # SSE 流式生成
        # ============================================================
        async def generate_stream():
            client_disconnected = False
            yield_count = 0
            full_answer = ""
            all_sources: List[Dict] = []
            run_id = ""
            phases: List[str] = []
            uncovered: List[str] = []

            try:
                # ---------- 路由决策 ----------
                if not collab_enabled or chat_request.mode == "fast":
                    # 简单模式：直接使用 GeneralAssistantAgent
                    logger.info("多Agent协作已禁用或模式为fast，使用单Agent模式")
                    from agents.general_assistant.general_assistant_agent import GeneralAssistantAgent

                    model_name = None
                    if chat_request.generation_config:
                        model_name = chat_request.generation_config.get("llm_model")

                    agent = GeneralAssistantAgent(model_name=model_name)
                    run_id = f"simple_{int(t0 * 1000)}"

                    yield MultiAgentEvent.planner_start(
                        run_id, "单Agent模式：直接回答..."
                    )
                    yield MultiAgentEvent.planner_complete(
                        run_id, is_complex=False, sub_questions=[], reasoning="单Agent模式"
                    )

                    async for result in agent.execute(
                        task=query, context=context, stream=True
                    ):
                        yield_count += 1
                        if yield_count % 10 == 0:
                            if await http_request.is_disconnected():
                                client_disconnected = True
                                break

                        try:
                            if result.get("type") == "chunk":
                                chunk = result.get("content", "")
                                full_answer += chunk
                                yield MultiAgentEvent.expert_thinking(
                                    run_id, "general_assistant", chunk, "thinking"
                                )
                            elif result.get("type") == "complete":
                                all_sources = result.get("sources", [])
                                yield MultiAgentEvent.expert_result(
                                    run_id, "general_assistant",
                                    full_answer, all_sources,
                                    confidence=0.85,
                                )
                        except (BrokenPipeError, ConnectionResetError):
                            client_disconnected = True
                            break

                    yield MultiAgentEvent.done(
                        run_id, full_answer, all_sources,
                        phases=["simple"],
                        total_latency_ms=(time.time() - t0) * 1000,
                    )
                    return

                # ---------- 深度模式：多Agent协作 ----------
                from agents.workflow.agent_workflow import AgentWorkflow

                workflow = AgentWorkflow()

                # 发送 planner_start
                yield MultiAgentEvent.planner_start(run_id or "pending")

                # 执行多Agent工作流
                agent_results = []
                selected_agents = []

                async for event in workflow.execute_workflow(
                    query=query,
                    context=context,
                    stream=True,
                ):
                    yield_count += 1
                    if yield_count % 10 == 0:
                        if await http_request.is_disconnected():
                            logger.info("客户端断开连接")
                            client_disconnected = True
                            break

                    try:
                        event_type = event.get("type", "")
                        event_run_id = event.get("run_id", "")
                        if event_run_id:
                            run_id = event_run_id

                        # ============================================================
                        # Phase 1: Planner 事件
                        # ============================================================
                        if event_type == "phase_change":
                            phase = event.get("phase", "")
                            phases.append(phase)

                            if phase == "planning":
                                if event.get("status") == "completed":
                                    decomp = event.get("decomposition", {})
                                    sub_qs = decomp.get("sub_questions", []) if isinstance(decomp, dict) else []
                                    is_complex = decomp.get("is_complex", False) if isinstance(decomp, dict) else False
                                    reasoning = decomp.get("reasoning", "") if isinstance(decomp, dict) else ""

                                    yield MultiAgentEvent.planner_complete(
                                        run_id,
                                        is_complex=is_complex,
                                        sub_questions=[
                                            {"id": sq.get("id", ""), "text": sq.get("text", "")}
                                            if isinstance(sq, dict) else {"id": getattr(sq, "id", ""), "text": getattr(sq, "text", "")}
                                            for sq in (decomp.get("sub_questions", []) if isinstance(decomp, dict) else [])
                                        ],
                                        reasoning=reasoning,
                                    )

                            elif phase == "executing":
                                # 检索阶段
                                yield MultiAgentEvent.retrieval_progress(
                                    run_id,
                                    status="completed" if not degradation_detected else "degraded",
                                    results_count=len(retrieval_results),
                                    degradation=degradation_detected,
                                    degradation_level=degradation_level,
                                )

                        # ============================================================
                        # Phase 2-3: Agent 状态 / 结果
                        # ============================================================
                        elif event_type == "agent_status":
                            agent_type = event.get("agent_type", "")
                            status = event.get("status", "")

                            if status == "running":
                                yield MultiAgentEvent.expert_thinking(
                                    run_id, agent_type, status="thinking",
                                    progress=event.get("progress", 0),
                                )
                            elif status in ("completed", "error"):
                                pass  # agent_result 事件会处理

                        elif event_type == "agent_result":
                            agent_type = event.get("agent_type", "")
                            content = event.get("content", "")
                            sources = event.get("sources", [])

                            agent_results.append({
                                "agent_type": agent_type,
                                "content": content,
                                "sources": sources,
                            })
                            if agent_type not in selected_agents:
                                selected_agents.append(agent_type)
                            all_sources.extend(sources)

                            yield MultiAgentEvent.expert_result(
                                run_id, agent_type, content, sources,
                                confidence=event.get("confidence", 0.5),
                                degradation_detected=degradation_detected,
                            )

                        # ============================================================
                        # Phase 4: Summary / Complete
                        # ============================================================
                        elif event_type == "phase_change" and event.get("phase") == "summarizing":
                            yield MultiAgentEvent.summary(run_id, status="generating")

                        elif event_type == "complete":
                            # 汇总最终结果
                            final_answer = ""
                            for r in agent_results:
                                if r.get("agent_type") == "summary":
                                    final_answer = r.get("content", "")
                                    break
                            if not final_answer:
                                # 合并所有 Agent 结果作为最终答案
                                parts = []
                                for r in agent_results:
                                    if not r.get("error"):
                                        parts.append(f"【{r.get('agent_type', '')}】\n{r.get('content', '')}")
                                final_answer = "\n\n".join(parts)

                            uncovered = event.get("uncovered_questions", [])
                            phases_completed = event.get("phases", phases)

                            yield MultiAgentEvent.summary(run_id, status="completed")
                            yield MultiAgentEvent.done(
                                run_id,
                                answer=final_answer,
                                sources=all_sources,
                                phases=phases_completed,
                                uncovered=uncovered,
                                total_latency_ms=(time.time() - t0) * 1000,
                            )

                        # ============================================================
                        # 错误处理
                        # ============================================================
                        elif event_type == "error":
                            yield MultiAgentEvent.error(
                                run_id,
                                event.get("content", "未知错误"),
                            )

                    except (asyncio.CancelledError, BrokenPipeError, ConnectionResetError, OSError):
                        logger.info("SSE连接断开")
                        client_disconnected = True
                        break

            except asyncio.CancelledError:
                logger.info("流式任务被取消")
                client_disconnected = True
            except (BrokenPipeError, ConnectionResetError, OSError):
                logger.info("连接错误，客户端已断开")
                client_disconnected = True
            except Exception as e:
                if not client_disconnected:
                    logger.error(f"多Agent流式生成失败: {e}", exc_info=True)
                    try:
                        yield MultiAgentEvent.error(run_id or "unknown", str(e))
                    except Exception:
                        pass

        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except Exception as e:
        logger.error(f"多Agent对话失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"多Agent对话失败: {str(e)}",
        )
