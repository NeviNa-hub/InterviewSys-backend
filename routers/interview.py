import asyncio
import os
import threading
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from core.run_store import agent_run_store
from schemas.requests import (
    CandidatePayload,
    GenerateReportPayload,
    InterviewMessagePayload,
    InterviewStartPayload,
)
from services.platform_service import (
    can_access_agent_run,
    ensure_platform_user,
    mark_interview_ended,
    record_interview_answer,
    record_interview_question,
)
from services.workspace_runtime import (
    INTERVIEW_REPORT_WORKFLOW,
    INTERVIEW_START_WORKFLOW,
    _interview_job_lock,
    build_interview_job_status,
    build_interview_record_payload,
    build_resume_message,
    call_interview_chat_compat,
    ensure_interview_started,
    ensure_project_selected,
    get_current_user,
    get_retry_context,
    get_running_interview_job,
    get_service,
    get_workspace_state_for_user,
    iter_text_chunks,
    load_candidate_state_for_user,
    persist_candidate_state,
    persist_workspace_state,
    run_interview_report_job,
    run_interview_start_job,
    to_stream_line,
)
from utils.auth_store import create_interview_record
from utils.langsmith_handler import tracing_context_if_enabled
from utils.user_history_store import THEME_MODES, UNSET_ROLE_NAME

router = APIRouter()


@router.post("/api/interview/start")
def start_interview(request: Request, payload: InterviewStartPayload):
    # 首个问题需要模型生成（实测约 3 分钟），改为后台任务：
    # 接口立即返回 run_id，前端轮询 /api/interview/start/status 获取结果。
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    ensure_project_selected(candidate_state, "interview")
    project_role = str(candidate_state.get("project_role_name") or "").strip()
    if project_role == UNSET_ROLE_NAME:
        project_role = ""
    selected_role = payload.role.strip() or project_role or "通用技术岗位"
    profile = ensure_platform_user(user)

    # 主题由前端在开始面试时随请求提交并在此保存，避免用户每次点选主题都调接口。
    theme_mode = (payload.theme_mode or "").strip().lower()
    if theme_mode:
        if theme_mode not in THEME_MODES:
            raise HTTPException(status_code=400, detail="不支持的主题模式。")
        workspace = get_workspace_state_for_user(user)
        workspace.setdefault("preferences", {})["theme_mode"] = theme_mode
        persist_workspace_state(user, workspace)

    with _interview_job_lock:
        # 同一会话已有启动任务时直接复用，避免重复点击产生两个后台任务。
        running_run_id = get_running_interview_job(candidate_state, INTERVIEW_START_WORKFLOW, "pending_start_run_id")
        if running_run_id:
            return {"status": "running", "run_id": running_run_id}
        candidate_state["project_role_name"] = selected_role
        run_id = agent_run_store.create(
            INTERVIEW_START_WORKFLOW,
            profile.get("platform_user_id", profile.get("id")),
            profile.get("organization_id"),
            {"role": selected_role, "conversation_id": candidate_state.get("conversation_id")},
        )
        candidate_state["pending_start_run_id"] = run_id
        persist_candidate_state(user, candidate_state)

    threading.Thread(
        target=run_interview_start_job,
        args=(user, run_id, candidate_state, selected_role, profile),
        name=f"interview-start-{run_id[:8]}",
        daemon=True,
    ).start()
    return {"status": "running", "run_id": run_id}


@router.get("/api/interview/start/status")
def get_interview_start_status(request: Request, run_id: str):
    # 轮询面试启动任务：running 时前端继续等待，completed 时返回最新 candidate。
    user = get_current_user(request)
    return build_interview_job_status(user, run_id, INTERVIEW_START_WORKFLOW)


@router.post("/api/interview/end")
def end_interview(request: Request, _: CandidatePayload):
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    ensure_project_selected(candidate_state, "interview")
    if not candidate_state.get("interview_started"):
        raise HTTPException(status_code=400, detail="当前会话还没有开始面试。")
    # 重复结束（双击或离开页面自动结束重试）直接返回，避免同一场面试归档多次。
    if candidate_state.get("interview_finished"):
        return {"candidate": candidate_state}
    candidate_state["interview_finished"] = True
    candidate_state["interview_score"] = get_service().calculate_interview_score(
        candidate_state.get("interview_state", {}),
        candidate_state.get("interview_history", []),
    )
    interview_state = candidate_state.get("interview_state", {})
    if interview_state:
        interview_state["finished"] = True
        candidate_state["interview_state"] = interview_state
    mark_interview_ended(interview_state.get("interview_task_id"), candidate_state["interview_score"])
    # 结束即归档：先落一条不含报告的历史记录，生成报告后再补全同一条记录。
    candidate_state["latest_report_record_id"] = create_interview_record(
        user_id=user["id"],
        **build_interview_record_payload(candidate_state),
    )
    persist_candidate_state(user, candidate_state)
    return {"candidate": candidate_state}


@router.post("/api/interview/report")
def generate_report(request: Request, _: GenerateReportPayload):
    # 报告需要汇总整场对话（实测约 10 分钟），同样改为后台任务：
    # 接口立即返回 run_id，前端轮询 /api/interview/report/status 获取结果。
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    ensure_project_selected(candidate_state, "interview")
    profile = ensure_platform_user(user)

    with _interview_job_lock:
        running_run_id = get_running_interview_job(candidate_state, INTERVIEW_REPORT_WORKFLOW, "pending_report_run_id")
        if running_run_id:
            return {"status": "running", "run_id": running_run_id}
        run_id = agent_run_store.create(
            INTERVIEW_REPORT_WORKFLOW,
            profile.get("platform_user_id", profile.get("id")),
            profile.get("organization_id"),
            {"conversation_id": candidate_state.get("conversation_id")},
        )
        candidate_state["pending_report_run_id"] = run_id
        persist_candidate_state(user, candidate_state)

    threading.Thread(
        target=run_interview_report_job,
        args=(user, run_id, candidate_state),
        name=f"interview-report-{run_id[:8]}",
        daemon=True,
    ).start()
    return {"status": "running", "run_id": run_id}


@router.get("/api/interview/report/status")
def get_interview_report_status(request: Request, run_id: str):
    # 轮询报告生成任务：running 时前端继续等待，completed 时返回最新 candidate。
    user = get_current_user(request)
    return build_interview_job_status(user, run_id, INTERVIEW_REPORT_WORKFLOW)


@router.get("/api/interview/report/download")
def download_latest_report(request: Request):
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    report_file = str(candidate_state.get("interview_report_file", "")).strip()
    if not report_file or not os.path.exists(report_file):
        raise HTTPException(status_code=404, detail="当前用户还没有可下载的报告文件。")
    return FileResponse(report_file, media_type="text/markdown; charset=utf-8", filename=os.path.basename(report_file))


@router.post("/api/interview/message")
def interview_message(request: Request, payload: InterviewMessagePayload):
    # 非流式面试回答处理：一次性返回完整下一轮回复。
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    ensure_project_selected(candidate_state, "interview")
    ensure_interview_started(candidate_state)

    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="回答不能为空。")

    candidate_state["interview_history"].append({"role": "user", "content": message})
    with tracing_context_if_enabled(
        "interview_chat",
        tags=["interview-mode"],
        metadata={"user_id": user["email"], "role": candidate_state.get("interview_state", {}).get("target_role", "")},
    ):
        result = call_interview_chat_compat(
            get_service(),
            message,
            candidate_state["interview_history"],
            candidate_state.get("interview_state", {}),
            candidate_state.get("interview_questions", []),
        )

    candidate_state["interview_state"] = result.get("state", candidate_state.get("interview_state", {}))
    evaluation_history = candidate_state["interview_state"].get("multi_agent", {}).get("evaluations", [])
    record_interview_answer(
        candidate_state["interview_state"].get("interview_task_id"),
        message,
        evaluation_history[-1] if evaluation_history else {},
    )
    candidate_state["interview_score"] = get_service().calculate_interview_score(
        candidate_state["interview_state"], candidate_state["interview_history"]
    )
    reply = str(result.get("reply", "")).strip() or "这轮没有成功生成追问，你可以再补充一下刚才的回答。"
    question_to_record = str(result.get("question_to_record", "")).strip()
    if question_to_record:
        candidate_state["interview_questions"].append(question_to_record)
        record_interview_question(
            candidate_state["interview_state"].get("interview_task_id"),
            question_to_record,
            result.get("evidence", []),
        )
    candidate_state["interview_history"].append({"role": "assistant", "content": reply, "status": "done"})
    if candidate_state.get("interview_state", {}).get("finished"):
        candidate_state["interview_finished"] = True
        mark_interview_ended(
            candidate_state["interview_state"].get("interview_task_id"),
            candidate_state["interview_score"],
        )
    persist_candidate_state(user, candidate_state)
    return {"candidate": candidate_state, "reply": reply, "action": str(result.get("action", "")).strip()}


@router.post("/api/interview/message/stream")
async def interview_message_stream(request: Request, payload: InterviewMessagePayload):
    # 流式面试回答处理：这是模拟面试模式最关键的接口之一。
    #
    # 和问答流式相比，面试流式多了 Agent Run：
    # - 每次用户回答都会创建一个 run_id。
    # - LangGraph / 多 Agent 执行时把节点事件写入 agent_run_store。
    # - 后端轮询这些事件并 yield 给前端。
    # - 前端用 AgentExecutionPanel 展示“分析简历/评估回答/检索知识”等过程。
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    ensure_project_selected(candidate_state, "interview")
    ensure_interview_started(candidate_state)

    action = (payload.action or "send").strip().lower()
    resume_prefix = ""
    if action == "send":
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="回答不能为空。")
        candidate_state["interview_history"].append({"role": "user", "content": message})
        model_history = candidate_state["interview_history"]
        model_state = candidate_state.get("interview_state", {})
    else:
        candidate_state["interview_history"], original_message, partial_reply = get_retry_context(candidate_state.get("interview_history", []))
        if action == "resume":
            resume_prefix = payload.partial_reply.strip() or partial_reply.strip()
        message = original_message if action == "retry" else build_resume_message(original_message, partial_reply, payload.partial_reply)
        model_history = candidate_state["interview_history"]
        model_state = candidate_state.get("interview_state", {})

    async def event_stream():
        streamed_text = ""
        status = "done"
        profile = ensure_platform_user(user)
        # run_id 是一次 Agent 工作流的唯一编号。
        # 它既用于前端取消生成，也用于断线后恢复结果。
        run_id = agent_run_store.create(
            "interview_turn",
            profile.get("platform_user_id", profile.get("id")),
            profile.get("organization_id"),
            {"message": message[:500], "action": action, "conversation_id": candidate_state.get("conversation_id"), "resume_prefix": resume_prefix},
        )
        candidate_state["pending_run_id"] = run_id
        # 先把 pending_run_id 持久化，防止前端连接断开后找不回本次运行。
        persist_candidate_state(user, candidate_state)
        try:
            yield to_stream_line({"type": "run_started", "run_id": run_id, "node": "workflow", "content": "面试工作流已启动"})
            if candidate_state.get("resume_text"):
                yield to_stream_line({"type": "status", "content": "正在分析简历..."})

            with tracing_context_if_enabled(
                "interview_chat_stream",
                tags=["interview-mode", "stream", action],
                metadata={"user_id": user["email"], "role": model_state.get("target_role", "")},
            ):
                task = asyncio.create_task(
                    asyncio.to_thread(
                        lambda: call_interview_chat_compat(
                            get_service(),
                            message,
                            model_history,
                            model_state,
                            candidate_state.get("interview_questions", []),
                            run_id,
                        )
                    )
                )

                emitted_sequences: set[int] = set()
                while not task.done():
                    if await request.is_disconnected():
                        # Network disconnect is not the same as an explicit stop.
                        # Keep the graph running so the client can recover by run_id.
                        # 网络断开不等于用户主动取消。
                        # 这里不 cancel 后端任务，而是让 Agent 继续跑，稍后可按 run_id 恢复。
                        status = "interrupted"
                        break
                    run_snapshot = agent_run_store.get(run_id) or {}
                    for event in run_snapshot.get("events", []):
                        sequence = int(event.get("sequence", 0))
                        if sequence in emitted_sequences:
                            continue
                        emitted_sequences.add(sequence)
                        if event.get("type") == "token":
                            streamed_text += str(event.get("content", ""))
                        # 把 Agent 节点事件原样转成 NDJSON 推给前端。
                        # 这就是前端“Agent 执行过程可视化”的数据来源。
                        yield to_stream_line(event)
                    await asyncio.wait({task}, timeout=0.08)

                if status == "interrupted":
                    candidate_state["interview_history"].append(
                        {"role": "assistant", "content": "这轮回复在生成过程中被中断了。", "status": "interrupted"}
                    )
                    persist_candidate_state(user, candidate_state)
                    return
                result = await task
                # Flush persisted events once more because a short model response
                # may finish between two 80 ms polling intervals.
                # 最后再刷一次事件，避免模型很快结束时漏掉最后几个 token/node 事件。
                final_snapshot = agent_run_store.get(run_id) or {}
                for event in [*final_snapshot.get("events", []), *result.get("events", [])]:
                    sequence = int(event.get("sequence", 0))
                    if sequence not in emitted_sequences:
                        emitted_sequences.add(sequence)
                        if event.get("type") == "token":
                            streamed_text += str(event.get("content", ""))
                        yield to_stream_line(event)

            next_state = result.get("state", model_state)
            reply = str(result.get("reply", "")).strip() or "这轮没有成功生成追问，你可以再补充一下刚才的回答。"
            question_to_record = str(result.get("question_to_record", "")).strip()
            # Rule-based fallback messages do not pass through model.stream(), so
            # only those rare paths use a small compatibility chunker.
            if not streamed_text:
                # 有些兜底回复不是模型流式产生的，而是后端规则直接返回完整文本。
                # 为了前端体验一致，这里把完整文本切成小段模拟 token 事件。
                for chunk in iter_text_chunks(reply):
                    if await request.is_disconnected():
                        status = "interrupted"
                        break
                    streamed_text += chunk
                    yield to_stream_line({"type": "token", "run_id": run_id, "node": "interview_agent", "content": chunk})

            final_text = resume_prefix + (reply if status == "done" else streamed_text)
            final_text = final_text or "这轮回复在生成过程中被中断了。"
            # 生成完成后，把 Agent 返回的新状态写回 candidate_state。
            # 这里会影响：面试分数、是否结束、已问问题、报告生成依据等。
            candidate_state["interview_state"] = next_state
            evaluation_history = next_state.get("multi_agent", {}).get("evaluations", [])
            record_interview_answer(
                next_state.get("interview_task_id"),
                message,
                evaluation_history[-1] if evaluation_history else {},
            )
            candidate_state["interview_score"] = get_service().calculate_interview_score(
                candidate_state["interview_state"], candidate_state["interview_history"]
            )
            if question_to_record:
                candidate_state["interview_questions"].append(question_to_record)
                record_interview_question(next_state.get("interview_task_id"), question_to_record, result.get("evidence", []))
            candidate_state["interview_history"].append({"role": "assistant", "content": final_text, "status": status})
            if candidate_state.get("interview_state", {}).get("finished") and status == "done":
                candidate_state["interview_finished"] = True
                mark_interview_ended(next_state.get("interview_task_id"), candidate_state["interview_score"])
            if status == "done":
                candidate_state["pending_run_id"] = ""
                candidate_state["last_completed_run_id"] = run_id
            persist_candidate_state(user, candidate_state)

            if status == "done":
                # done 事件是前端同步最终状态的关键。
                # 前端收到 candidate 后，会用后端状态覆盖本地乐观状态。
                yield to_stream_line(
                    {
                        "type": "done",
                        "candidate": candidate_state,
                        "reply": final_text,
                        "action": str(result.get("action", "")).strip(),
                        "run_id": run_id,
                        "evidence": result.get("evidence", []),
                        "evidence_judgement": result.get("evidence_judgement", {}),
                    }
                )
        except Exception as exc:
            if agent_run_store.is_cancelled(run_id):
                candidate_state["pending_run_id"] = ""
                candidate_state["interview_history"].append(
                    {"role": "assistant", "content": streamed_text or "本轮生成已由用户停止。", "status": "interrupted"}
                )
                persist_candidate_state(user, candidate_state)
                return
            error_text = str(exc) or "面试流式响应失败，请稍后重试。"
            candidate_state["pending_run_id"] = ""
            candidate_state["interview_history"].append({"role": "assistant", "content": error_text, "status": "interrupted"})
            persist_candidate_state(user, candidate_state)
            agent_run_store.append_event(run_id, "run_error", "workflow", detail=error_text)
            yield to_stream_line({"type": "run_error", "run_id": run_id, "node": "workflow", "detail": error_text})

    return StreamingResponse(
        event_stream(), media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/api/interview/runs/{run_id}/recover")
def recover_interview_run(request: Request, run_id: str):
    """Persist and return a completed graph result after a client disconnect."""
    user = get_current_user(request)
    profile = ensure_platform_user(user)
    run = agent_run_store.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="运行记录不存在或已过期。")
    if not can_access_agent_run(profile, run):
        raise HTTPException(status_code=403, detail="无权恢复该运行记录。")
    if run.get("status") == "running":
        raise HTTPException(status_code=409, detail="模型仍在生成，请稍后重试恢复。")
    if run.get("status") != "completed":
        raise HTTPException(status_code=409, detail="该运行未成功完成，无法恢复。")

    result = run.get("result") or {}
    reply = str(result.get("reply", "")).strip()
    if not reply:
        raise HTTPException(status_code=409, detail="运行结果中没有可恢复的回复。")

    candidate_state = load_candidate_state_for_user(user)
    run_input = run.get("input") or {}
    run_conversation_id = run_input.get("conversation_id")
    if run_conversation_id and run_conversation_id != candidate_state.get("conversation_id"):
        raise HTTPException(status_code=409, detail="请切换到原会话后恢复该运行。")
    if run_input.get("action") == "resume":
        reply = str(run_input.get("resume_prefix") or "") + reply
    if candidate_state.get("pending_run_id") != run_id:
        if not candidate_state.get("pending_run_id") and candidate_state.get("last_completed_run_id") == run_id:
            return {"candidate": candidate_state, "reply": reply, "run_id": run_id, "evidence": result.get("evidence", []), "recovered": False}
        raise HTTPException(status_code=409, detail="当前会话没有该轮待恢复的回复。")
    history = candidate_state.get("interview_history", [])
    recovered_message = {"role": "assistant", "content": reply, "status": "done"}
    if history and history[-1].get("role") == "assistant" and history[-1].get("status") in {"generating", "interrupted"}:
        history[-1] = recovered_message
    elif not history or history[-1].get("content") != reply:
        history.append(recovered_message)
    candidate_state["interview_history"] = history
    if result.get("state"):
        candidate_state["interview_state"] = result["state"]
        candidate_state["interview_finished"] = bool(result["state"].get("finished"))
    question = str(result.get("question_to_record", "")).strip()
    if question and question not in candidate_state.get("interview_questions", []):
        candidate_state.setdefault("interview_questions", []).append(question)
    evaluation_history = candidate_state.get("interview_state", {}).get("multi_agent", {}).get("evaluations", [])
    record_interview_answer(
        candidate_state.get("interview_state", {}).get("interview_task_id"),
        str((run.get("input") or {}).get("message", "")),
        evaluation_history[-1] if evaluation_history else {},
    )
    record_interview_question(
        candidate_state.get("interview_state", {}).get("interview_task_id"),
        question,
        result.get("evidence", []),
    )
    candidate_state["interview_score"] = get_service().calculate_interview_score(
        candidate_state.get("interview_state", {}), history
    )
    candidate_state["last_completed_run_id"] = run_id
    candidate_state["pending_run_id"] = ""
    if candidate_state.get("interview_finished"):
        mark_interview_ended(
            candidate_state.get("interview_state", {}).get("interview_task_id"),
            candidate_state["interview_score"],
        )
    persist_candidate_state(user, candidate_state)
    return {
        "candidate": candidate_state,
        "reply": reply,
        "run_id": run_id,
        "evidence": result.get("evidence", []),
        "recovered": True,
    }
