import asyncio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from schemas.requests import CandidatePayload, QaMessagePayload
from services.platform_service import ensure_platform_user
from services.workspace_runtime import (
    build_resume_message,
    ensure_project_selected,
    get_current_user,
    get_retry_context,
    get_service,
    iter_qa_chat_stream,
    load_candidate_state_for_user,
    persist_candidate_state,
    to_stream_line,
)
from typing import Any
from utils.langsmith_handler import tracing_context_if_enabled

router = APIRouter()


@router.post("/api/qa/clear")
def clear_qa_history(request: Request, _: CandidatePayload):
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    candidate_state["qa_history"] = []
    persist_candidate_state(user, candidate_state)
    return {"candidate": candidate_state}


@router.post("/api/qa/chat")
def qa_chat(request: Request, payload: QaMessagePayload):
    # 非流式问答：一次性生成完整答案再返回。
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    ensure_project_selected(candidate_state, "qa")
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="消息不能为空。")

    candidate_state["qa_history"].append({"role": "user", "content": message})
    profile = ensure_platform_user(user)
    tool_context = {
        "user_id": user["email"],
        "organization_id": profile.get("organization_id"),
        "resume_text": candidate_state.get("resume_text", ""),
    }
    with tracing_context_if_enabled("qa_chat", tags=["qa-mode"], metadata={"user_id": user["email"], "mode": "qa"}):
        answer = get_service().qa_chat(message, candidate_state["qa_history"], tool_context).strip()
    answer = answer or "这次没有成功生成回答，请稍后重试。"
    candidate_state["qa_history"].append({"role": "assistant", "content": answer, "status": "done"})
    persist_candidate_state(user, candidate_state)
    return {"candidate": candidate_state, "reply": answer}


@router.post("/api/qa/chat/stream")
async def qa_chat_stream(request: Request, payload: QaMessagePayload):
    # 流式问答：后端会持续产出 status / chunk / done 事件。
    #
    # FastAPI 关键点：
    # - 普通接口 return dict，前端一次性拿到 JSON。
    # - 流式接口 return StreamingResponse，内部生成器不断 yield 文本行。
    #
    # 前端关键点：
    # - fetch 读取这个响应体。
    # - getReader() 持续拿到每一行 NDJSON。
    # - 解析到 chunk 就追加到聊天气泡。
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    ensure_project_selected(candidate_state, "qa")
    action = (payload.action or "send").strip().lower()
    profile = ensure_platform_user(user)
    resume_prefix = ""
    tool_context = {
        "user_id": user["email"],
        "organization_id": profile.get("organization_id"),
        "resume_text": candidate_state.get("resume_text", ""),
    }

    if action == "send":
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="消息不能为空。")
        candidate_state["qa_history"].append({"role": "user", "content": message})
        model_history = candidate_state["qa_history"]
    else:
        candidate_state["qa_history"], original_message, partial_reply = get_retry_context(candidate_state.get("qa_history", []))
        if action == "resume":
            resume_prefix = payload.partial_reply.strip() or partial_reply.strip()
        message = original_message if action == "retry" else build_resume_message(original_message, partial_reply, payload.partial_reply)
        model_history = candidate_state["qa_history"] if action == "retry" else candidate_state["qa_history"][:-1]

    async def event_stream():
        # event_stream 是一个异步生成器。
        # 每次 yield 一行 JSON，浏览器端就能更早收到一段内容。
        streamed_text = ""
        status = "done"
        try:
            yield to_stream_line({"type": "status", "content": "正在检索知识库..."})
            yield to_stream_line({"type": "status", "content": "正在组织回答..."})

            loop = asyncio.get_running_loop()
            chunk_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

            def produce_model_chunks() -> None:
                # LangChain/模型 SDK 多数是同步迭代器。
                # 为了不阻塞 FastAPI 的事件循环，把同步模型流放到单独线程里跑，
                # 再通过 asyncio.Queue 把 chunk 送回异步 event_stream。
                try:
                    with tracing_context_if_enabled(
                        "qa_chat_stream",
                        tags=["qa-mode", "stream", action],
                        metadata={"user_id": user["email"], "mode": "qa"},
                    ):
                        for model_chunk in iter_qa_chat_stream(get_service(), message, model_history, tool_context):
                            loop.call_soon_threadsafe(chunk_queue.put_nowait, ("chunk", model_chunk))
                except Exception as producer_error:
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, ("error", producer_error))
                finally:
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, ("done", None))

            producer_task = asyncio.create_task(asyncio.to_thread(produce_model_chunks))
            while True:
                item_type, item = await chunk_queue.get()
                if item_type == "done":
                    break
                if item_type == "error":
                    raise item
                if await request.is_disconnected():
                    # 浏览器断开连接时，不继续向前端 yield。
                    # 问答模式这里把本轮状态标记为 interrupted。
                    status = "interrupted"
                    producer_task.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)
                    break
                chunk = str(item or "")
                streamed_text += chunk
                # chunk 事件是真正展示在 AI 气泡里的文本增量。
                yield to_stream_line({"type": "chunk", "content": chunk})

            final_text = (resume_prefix + streamed_text) or "这次回复在生成过程中被中断了。"
            candidate_state["qa_history"].append({"role": "assistant", "content": final_text, "status": status})
            # 流式结束后再持久化完整 assistant 回复。
            # 这样刷新页面后，问答历史不会丢失。
            persist_candidate_state(user, candidate_state)

            if status == "done":
                yield to_stream_line({"type": "done", "candidate": candidate_state, "reply": final_text})
        except Exception as exc:
            error_text = str(exc) or "问答流式响应失败，请稍后重试。"
            candidate_state["qa_history"].append({"role": "assistant", "content": error_text, "status": "interrupted"})
            persist_candidate_state(user, candidate_state)
            yield to_stream_line({"type": "error", "detail": error_text})

    return StreamingResponse(
        event_stream(), media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
