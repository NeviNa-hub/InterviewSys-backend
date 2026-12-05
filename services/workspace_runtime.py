import inspect
import json
import os
import threading
from agent.agent_tools import get_city, get_weather
from agent.interview_role_manager import InterviewRoleManager
from copy import deepcopy
from crud.workspace import load_workspace, save_workspace
from datetime import datetime
from fastapi import HTTPException, Request, Response
from core.cache import response_cache
from core.run_store import agent_run_store
from core.settings import platform_settings
from services.platform_service import (
    can_access_agent_run,
    create_interview_task,
    ensure_platform_user,
    finalize_interview_task,
    get_interview_template_profile,
    list_configured_role_names,
    record_interview_question,
)
from typing import Any
from utils.auth_store import (
    create_interview_record,
    get_user_by_session,
    list_interview_records,
    update_interview_record,
)
from utils.langsmith_handler import get_langsmith_settings_from_env, tracing_context_if_enabled
from utils.logger_handler import logger
from utils.path_tool import get_abs_path
from utils.user_history_store import (
    RESUME_SOURCE_PROJECT,
    UNSET_ROLE_NAME,
    WORKSPACE_MODES,
    create_empty_candidate_state,
    get_active_candidate_state,
    get_active_conversation,
    get_active_project,
    get_conversation_by_id,
    get_project_by_id,
    get_theme_mode,
    list_workspace_projects,
    resolve_candidate_state,
    update_active_candidate_state,
)

SESSION_COOKIE_NAME = "interview_session"


ROLE_OPTIONS = [
    "后端开发",
    "前端开发",
    "数据分析",
    "算法工程",
    "Agent 开发",
    "产品经理",
    "通用技术岗位",
]


QA_WELCOME = {
    "title": "问答模式",
    "caption": "基于知识库和模型能力回答你的问题。",
    "empty_title": "很高兴为你服务",
    "empty_description": [
        "我是你的专业技术面试助手。",
        "你可以直接提技术问题，或者告诉我你正在准备的岗位方向。",
        "我会结合知识库内容和模型能力，给出结构化、清晰的回答。",
    ],
}


INTERVIEW_WELCOME = {
    "title": "模拟面试",
    "caption": "支持按岗位面试，也支持上传简历后按“岗位 + 简历”进行定制化提问。",
    "empty_title": "欢迎开始模拟面试",
    "empty_description": [
        "请选择目标岗位，也可以额外上传简历。",
        "如果上传了简历，我会结合你的经历和岗位要求来提问。",
        "面试结束后，系统会生成分数和结构化面试报告。",
    ],
}


HISTORY_META = {
    "title": "历史记录",
    "caption": "查看过往的模拟面试记录、分数和报告文件。",
}


QA_PENDING_MESSAGE = "面试助手正在整理答案中..."


INTERVIEW_PENDING_MESSAGE = "面试官正在组织语言中..."


ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


def get_weather_snapshot() -> dict[str, str]:
    # 页面右上角天气卡片需要的数据来源。
    # 天气来自外部 HTTP，bootstrap 和几乎所有工作区写接口都会读取，必须加短缓存。
    cached = response_cache.get_json("weather:snapshot")
    if isinstance(cached, dict):
        return cached
    try:
        city = str(get_city.invoke({}))
    except Exception:
        city = "未知城市"
    try:
        weather = str(get_weather.invoke({"city": city}))
    except Exception:
        weather = "天气获取失败，请稍后重试。"
    snapshot = {"city": city, "text": weather}
    failed = "失败" in weather or city == "未知城市"
    response_cache.set_json("weather:snapshot", snapshot, ttl_seconds=60 if failed else 600)
    return snapshot


def to_stream_line(payload: dict[str, Any]) -> str:
    # 流式接口统一使用“每行一个 JSON 事件”的格式返回给前端。
    return json.dumps(payload, ensure_ascii=False) + "\n"


def iter_text_chunks(text: str, chunk_size: int = 10):
    content = str(text or "")
    for index in range(0, len(content), chunk_size):
        yield content[index : index + chunk_size]


def get_current_user(request: Request, required: bool = True) -> dict[str, Any] | None:
    # 几乎所有需要登录态的接口，都会先走这个函数：
    # 从 Cookie 里取 session_token，再去数据库反查当前用户。
    token = request.cookies.get(SESSION_COOKIE_NAME, "")
    user = get_user_by_session(token)
    if required and not user:
        raise HTTPException(status_code=401, detail="当前未登录或登录已失效，请重新登录。")
    return user


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=platform_settings.secure_cookie,
        max_age=7 * 24 * 60 * 60,
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE_NAME)


def normalize_pending_messages(state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    # 如果用户上一次流式生成时中断了，
    # 这里会把残留的 generating 消息改成 interrupted，避免前端误判状态。
    updated = False
    placeholders = {QA_PENDING_MESSAGE, INTERVIEW_PENDING_MESSAGE}
    for history_key in ["qa_history", "interview_history"]:
        for message in state.get(history_key, []) or []:
            if message.get("role") == "assistant" and message.get("status") == "generating":
                message["status"] = "interrupted"
                content = str(message.get("content", "")).strip()
                if not content or content in placeholders:
                    message["content"] = "上一条回复因网络波动或中断未能完整生成，你可以选择继续生成或重试本轮回答。"
                else:
                    message["content"] = content + "\n\n[这条回复在生成过程中中断了，可继续生成或重试。]"
                updated = True
    return state, updated


def get_workspace_state_for_user(user: dict[str, Any]) -> dict[str, Any]:
    storage_key = user["email"]
    workspace = load_workspace(user)
    # 没有任何项目时跳过会话 state 归一化——没有 active 会话可归拢。
    if workspace.get("projects"):
        candidate_state = get_active_candidate_state(workspace)
        candidate_state, updated = normalize_pending_messages(candidate_state)
        if updated:
            update_active_candidate_state(workspace, candidate_state)
            save_workspace(user, workspace)
    return workspace


def build_candidate_state_from_workspace(user: dict[str, Any], workspace: dict[str, Any]) -> dict[str, Any]:
    """基于已加载的工作区构建当前会话 candidate，避免 bootstrap 重复读盘。"""
    storage_key = user["email"]
    conversation = get_active_conversation(workspace)
    project = get_active_project(workspace)
    # 没有任何项目/会话时返回空 candidate，由前端引导用户新建项目。
    if not project or not conversation:
        empty_state = create_empty_candidate_state()
        return {
            "user_id": storage_key,
            "display_name": user["display_name"],
            "email": user["email"],
            "project_id": "",
            "project_name": "",
            "project_mode": "",
            "project_role_name": UNSET_ROLE_NAME,
            "project_company": "",
            "project_city": "",
            "project_jd_text": "",
            "conversation_id": "",
            "conversation_name": "",
            "conversation_preferred_mode": "qa",
            **empty_state,
        }
    state = resolve_candidate_state(project, conversation)
    return {
        "user_id": storage_key,
        "display_name": user["display_name"],
        "email": user["email"],
        "project_id": project["id"],
        "project_name": project["name"],
        "project_mode": project.get("mode", "qa"),
        "project_role_name": project.get("role_name") or UNSET_ROLE_NAME,
        "project_company": project.get("company", ""),
        "project_city": project.get("city", ""),
        "project_jd_text": project.get("jd_text", ""),
        "conversation_id": conversation["id"],
        "conversation_name": conversation["name"],
        "conversation_preferred_mode": conversation.get("preferred_mode", "qa"),
        **state,
    }


def load_candidate_state_for_user(user: dict[str, Any]) -> dict[str, Any]:
    workspace = get_workspace_state_for_user(user)
    return build_candidate_state_from_workspace(user, workspace)


def persist_candidate_state(user: dict[str, Any], state: dict[str, Any]) -> None:
    workspace = get_workspace_state_for_user(user)
    update_active_candidate_state(
        workspace,
        {
            "interview_history": state.get("interview_history", []),
            "qa_history": state.get("qa_history", []),
            "interview_questions": state.get("interview_questions", []),
            "interview_started": state.get("interview_started", False),
            "interview_finished": state.get("interview_finished", False),
            "interview_report": state.get("interview_report", ""),
            "interview_report_file": state.get("interview_report_file", ""),
            "latest_report_record_id": state.get("latest_report_record_id"),
            "resume_text": state.get("resume_text", ""),
            "resume_filename": state.get("resume_filename", ""),
            "resume_source": state.get("resume_source", RESUME_SOURCE_PROJECT),
            "interview_score": state.get("interview_score", 0),
            "interview_state": state.get("interview_state", {}),
            "pending_run_id": state.get("pending_run_id", ""),
            "last_completed_run_id": state.get("last_completed_run_id", ""),
            "pending_start_run_id": state.get("pending_start_run_id", ""),
            "pending_report_run_id": state.get("pending_report_run_id", ""),
        },
        conversation_id=state.get("conversation_id"),
    )
    role_name = str(state.get("project_role_name") or "").strip()
    if role_name and role_name != UNSET_ROLE_NAME:
        project = get_project_by_id(workspace, str(state.get("project_id") or "")) or get_active_project(workspace)
        project["role_name"] = role_name
    save_workspace(user, workspace)


INTERVIEW_START_WORKFLOW = "interview_start"


INTERVIEW_REPORT_WORKFLOW = "interview_report"


_interview_job_lock = threading.Lock()


def persist_conversation_state_patch(user: dict[str, Any], conversation_id: str, patch: dict[str, Any]) -> None:
    """按会话 ID 定向写入字段，避免后台任务完成时覆盖用户此间修改的其他内容。"""
    if not conversation_id:
        raise ValueError("缺少会话标识，无法保存后台任务结果。")
    workspace = get_workspace_state_for_user(user)
    conversation = get_conversation_by_id(workspace, conversation_id)
    if not conversation:
        raise ValueError("原会话已删除，无法保存后台任务结果。")
    # 在会话最新状态上合并补丁，而不是整份覆盖，保留期间新增的问答、简历等修改。
    state = dict(conversation.get("state") or {})
    state.update(patch)
    update_active_candidate_state(workspace, state, conversation_id=conversation_id)
    save_workspace(user, workspace)


def get_running_interview_job(candidate_state: dict[str, Any], workflow: str, pending_field: str) -> str:
    """返回当前会话仍在运行的同类后台任务 ID，供重复提交时复用。"""
    run_id = str(candidate_state.get(pending_field) or "").strip()
    if not run_id:
        return ""
    run = agent_run_store.get(run_id)
    if not run or run.get("status") != "running" or run.get("workflow") != workflow:
        return ""
    run_conversation_id = str((run.get("input") or {}).get("conversation_id") or "")
    if run_conversation_id != str(candidate_state.get("conversation_id") or ""):
        return ""
    return run_id


def build_interview_job_status(user: dict[str, Any], run_id: str, workflow: str) -> dict[str, Any]:
    """构建面试后台任务的轮询响应；完成时返回当前会话最新 candidate。"""
    profile = ensure_platform_user(user)
    run = agent_run_store.get(run_id)
    if not run or run.get("workflow") != workflow:
        raise HTTPException(status_code=404, detail="任务不存在或已过期。")
    if not can_access_agent_run(profile, run):
        raise HTTPException(status_code=403, detail="无权查看该任务状态。")
    status = str(run.get("status") or "running")
    payload: dict[str, Any] = {"run_id": run_id, "status": status, "node": run.get("current_node", "")}
    if status == "failed":
        payload["detail"] = str(run.get("error") or "任务执行失败，请稍后重试。")
        return payload
    if status == "cancelled":
        payload["detail"] = "任务已取消。"
        return payload
    if status != "completed":
        return payload
    run_conversation_id = str((run.get("input") or {}).get("conversation_id") or "")
    candidate_state = load_candidate_state_for_user(user)
    if run_conversation_id and candidate_state.get("conversation_id") != run_conversation_id:
        payload["detail"] = "任务已完成，请切换回原面试会话查看结果。"
        return payload
    payload["candidate"] = candidate_state
    return payload


def run_interview_start_job(
    user: dict[str, Any],
    run_id: str,
    candidate_state: dict[str, Any],
    selected_role: str,
    profile: dict[str, Any],
) -> None:
    """后台执行面试启动（生成首个问题），完成后按发起会话定向落库。"""
    conversation_id = str(candidate_state.get("conversation_id") or "")
    try:
        with tracing_context_if_enabled(
            "start_interview",
            tags=["interview-mode", "start"],
            metadata={"user_id": user["email"], "role": selected_role},
        ):
            template_profile = get_interview_template_profile(profile, selected_role)
            if template_profile.get("dimensions") or template_profile.get("question_bank"):
                get_service().role_manager.set_runtime_profile(
                    selected_role,
                    template_profile.get("dimensions", []),
                    [item.get("name", "") for item in template_profile.get("dimensions", [])],
                    template_profile.get("question_bank", []),
                )
            try:
                start_result = get_service().start_role_interview(
                    selected_role,
                    candidate_state.get("interview_history", []),
                    candidate_state.get("resume_text", ""),
                    candidate_state.get("resume_filename", ""),
                    {
                        "user_id": user["email"],
                        "platform_user_id": profile.get("platform_user_id", profile.get("id")),
                        "organization_id": profile.get("organization_id"),
                    },
                )
            except Exception as exc:
                logger.exception("Failed to generate the first interview question, falling back to role template: %s", exc)
                fallback_state = get_service().state_machine.start_interview(selected_role)
                fallback_question = role_manager.get_first_question(selected_role)
                fallback_state = get_service().state_machine.update_current_question(fallback_state, fallback_question)
                fallback_state.setdefault("multi_agent", {})
                fallback_state["fallback_reason"] = "first_question_generation_failed"
                start_result = {
                    "question": fallback_question,
                    "question_to_record": fallback_question,
                    "state": fallback_state,
                    "evidence": [],
                }

        # 本轮岗位与简历来源随面试快照保存，之后修改项目默认值不会改写历史练习。
        start_result["state"]["project_profile"] = {
            "role_name": selected_role,
            "company": candidate_state.get("project_company", ""),
            "city": candidate_state.get("project_city", ""),
            "jd_text": candidate_state.get("project_jd_text", ""),
        }
        start_result["state"]["resume_source"] = candidate_state.get("resume_source", RESUME_SOURCE_PROJECT)
        first_question = start_result["question"]
        try:
            task_id = create_interview_task(profile, selected_role, conversation_id, run_id=run_id)
        except Exception as exc:
            logger.warning("Failed to create interview task, continuing without dashboard task: %s", exc)
            task_id = None
        start_result["state"]["interview_task_id"] = task_id
        if template_profile:
            configured_plan = template_profile.get("dimensions", [])
            if not configured_plan and template_profile.get("question_bank"):
                seen_dimensions: set[str] = set()
                configured_plan = []
                for item in template_profile.get("question_bank", []):
                    dimension_name = str(item.get("dimension", "")).strip()
                    if dimension_name and dimension_name not in seen_dimensions:
                        seen_dimensions.add(dimension_name)
                        configured_plan.append(
                            {
                                "name": dimension_name,
                                "focus": f"{dimension_name} 相关能力、项目经验与问题解决思路",
                            }
                        )
            start_result["state"].setdefault("multi_agent", {})
            start_result["state"]["multi_agent"]["template_profile"] = template_profile
            start_result["state"]["multi_agent"].setdefault("interview_plan", configured_plan)
            start_result["state"]["multi_agent"].setdefault("question_bank", template_profile.get("question_bank", []))
            start_result["state"]["configured_question_count"] = template_profile.get("question_count", 8)
        try:
            record_interview_question(task_id, first_question, start_result.get("evidence", []))
        except Exception as exc:
            logger.warning("Failed to record first interview question: %s", exc)
        opener = (
            f"你好，我们今天面试的岗位是 {selected_role}。"
            + ("我也会结合你上传的简历来提问。\n\n" if candidate_state.get("resume_text") else "我们先按岗位要求展开。\n\n")
            + first_question
        )
        patch = {
            "interview_history": [{"role": "assistant", "content": opener, "status": "done"}],
            "interview_questions": [str(start_result.get("question_to_record", first_question)).strip() or first_question],
            "interview_report": "",
            "interview_report_file": "",
            "latest_report_record_id": None,
            "interview_score": 0,
            "interview_started": True,
            "interview_finished": False,
            "interview_state": start_result["state"],
            "pending_start_run_id": "",
        }
        persist_conversation_state_patch(user, conversation_id, patch)
        agent_run_store.append_event(run_id, "run_finished", "workflow", result={"conversation_id": conversation_id})
    except Exception as exc:
        logger.exception("Failed to run interview start job %s: %s", run_id, exc)
        try:
            persist_conversation_state_patch(user, conversation_id, {"pending_start_run_id": ""})
        except Exception as persist_exc:
            logger.warning("Failed to clear pending start run id for conversation %s: %s", conversation_id, persist_exc)
        agent_run_store.append_event(run_id, "run_error", "workflow", detail="面试启动失败，请稍后重试。")


def build_interview_record_payload(candidate_state: dict[str, Any]) -> dict[str, Any]:
    """组装历史面试记录字段；结束归档与报告生成共用同一份快照来源。"""
    interview_state = candidate_state.get("interview_state", {})
    return {
        "role_name": interview_state.get("target_role", ""),
        "resume_filename": interview_state.get("resume_filename", candidate_state.get("resume_filename", "")),
        "score": int(candidate_state.get("interview_score") or 0),
        "report_text": candidate_state.get("interview_report", ""),
        "report_file": candidate_state.get("interview_report_file", ""),
        "history_json": json.dumps(candidate_state.get("interview_history", []), ensure_ascii=False),
        "interview_state_json": json.dumps(interview_state, ensure_ascii=False),
    }


def run_interview_report_job(user: dict[str, Any], run_id: str, candidate_state: dict[str, Any]) -> None:
    """后台执行面试报告生成，完成后按发起会话定向落库。"""
    conversation_id = str(candidate_state.get("conversation_id") or "")
    try:
        with tracing_context_if_enabled(
            "interview_report",
            tags=["interview-mode", "report"],
            metadata={"user_id": user["email"], "role": candidate_state.get("interview_state", {}).get("target_role", "")},
        ):
            candidate_state["interview_score"] = get_service().calculate_interview_score(
                candidate_state.get("interview_state", {}),
                candidate_state.get("interview_history", []),
            )
            candidate_state["interview_report"] = get_service().generate_report(
                candidate_state.get("interview_history", []),
                candidate_state.get("interview_questions", []),
                candidate_state.get("interview_state", {}),
            )
            candidate_state["interview_report_file"] = save_interview_report_file(candidate_state)
            # 结束面试时已归档过一场，这里补全同一条记录；旧版会话没有归档记录时回退新建。
            record_payload = build_interview_record_payload(candidate_state)
            record_id = int(candidate_state.get("latest_report_record_id") or 0)
            if record_id and update_interview_record(record_id, user["id"], **record_payload):
                candidate_state["latest_report_record_id"] = record_id
            else:
                candidate_state["latest_report_record_id"] = create_interview_record(
                    user_id=user["id"],
                    **record_payload,
                )
            finalize_interview_task(
                candidate_state.get("interview_state", {}).get("interview_task_id"),
                candidate_state["interview_score"],
                candidate_state["interview_report"],
                candidate_state["interview_report_file"],
                candidate_state.get("interview_state", {}).get("multi_agent", {}).get("last_evidence", []),
            )
        patch = {
            "interview_score": candidate_state["interview_score"],
            "interview_report": candidate_state["interview_report"],
            "interview_report_file": candidate_state["interview_report_file"],
            "latest_report_record_id": candidate_state["latest_report_record_id"],
            "pending_report_run_id": "",
        }
        persist_conversation_state_patch(user, conversation_id, patch)
        agent_run_store.append_event(run_id, "run_finished", "workflow", result={"conversation_id": conversation_id})
    except Exception as exc:
        logger.exception("Failed to run interview report job %s: %s", run_id, exc)
        try:
            persist_conversation_state_patch(user, conversation_id, {"pending_report_run_id": ""})
        except Exception as persist_exc:
            logger.warning("Failed to clear pending report run id for conversation %s: %s", conversation_id, persist_exc)
        agent_run_store.append_event(run_id, "run_error", "workflow", detail="报告生成失败，请稍后重试。")


def build_user_profile(user: dict[str, Any] | None, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """构建前端登录态信息；profile 已加载时直接复用，避免重复查库。"""
    if not user:
        return {"authenticated": False, "user": None}
    resolved_profile = profile if profile is not None else ensure_platform_user(user)
    return {
        "authenticated": True,
        "user": {
            "id": user["id"],
            "email": user["email"],
            "display_name": user["display_name"],
            "role": resolved_profile.get("role", "candidate"),
            "organization_id": resolved_profile.get("organization_id"),
        },
    }


def build_app_payload(user: dict[str, Any] | None) -> dict[str, Any]:
    # 一次请求只加载一次工作区，并复用平台用户档案，避免 bootstrap 重复读盘/查库。
    workspace = get_workspace_state_for_user(user) if user else None
    candidate = build_candidate_state_from_workspace(user, workspace) if user else None
    history_records = list_interview_records(user["id"]) if user else []
    profile = ensure_platform_user(user) if user else None
    role_options = list(ROLE_OPTIONS)
    if profile:
        try:
            for role_name in list_configured_role_names(profile):
                if role_name not in role_options:
                    role_options.append(role_name)
        except Exception as exc:
            logger.warning("Failed to load configured role options: %s", exc)
    return {
        "auth": build_user_profile(user, profile),
        "candidate": candidate,
        "history_records": history_records,
        "workspace": {
            "projects": list_workspace_projects(workspace) if workspace else [],
            "active_project_id": workspace.get("active_project_id") if workspace else "",
            "active_conversation_id": workspace.get("active_conversation_id") if workspace else "",
            "active_project_ids": workspace.get("active_project_ids") if workspace else {},
            "active_conversation_ids": workspace.get("active_conversation_ids") if workspace else {},
            "onboarding_completed": bool(workspace.get("onboarding_completed", False)) if workspace else False,
        },
        "weather": get_weather_snapshot(),
        "langsmith": get_langsmith_settings_from_env(),
        "preferences": {"theme_mode": get_theme_mode(workspace)},
        "meta": {
            "role_options": role_options,
            "qa": QA_WELCOME,
            "interview": INTERVIEW_WELCOME,
            "history": HISTORY_META,
        },
    }


def save_interview_report_file(candidate_state: dict[str, Any]) -> str:
    report_dir = get_abs_path("data/interview_reports")
    os.makedirs(report_dir, exist_ok=True)

    safe_name = str(candidate_state.get("display_name", "user")).strip().replace(" ", "_")
    safe_name = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in safe_name) or "user"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(report_dir, f"{safe_name}_{timestamp}_interview_report.md")

    interview_state = candidate_state.get("interview_state", {})
    role_name = interview_state.get("target_role", "") or "未设置岗位"
    resume_name = interview_state.get("resume_filename", candidate_state.get("resume_filename", "")) or "未上传简历"
    score = candidate_state.get("interview_score", 0)
    report_content = candidate_state.get("interview_report", "")

    document = (
        "# 模拟面试报告\n\n"
        f"- 用户名：{candidate_state.get('display_name', '')}\n"
        f"- 账号：{candidate_state.get('email', '')}\n"
        f"- 目标岗位：{role_name}\n"
        f"- 简历文件：{resume_name}\n"
        f"- 面试得分：{score} / 100\n"
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        "---\n\n"
        f"{report_content}\n"
    )
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(document)
    return file_path


def get_retry_context(history: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, str]:
    if not history:
        raise HTTPException(status_code=400, detail="当前没有可继续的历史消息。")

    base_history = deepcopy(history)
    partial_reply = ""
    if base_history and base_history[-1].get("role") == "assistant":
        partial_reply = str(base_history[-1].get("content", "")).strip()
        base_history.pop()

    for message in reversed(base_history):
        if message.get("role") == "user":
            return base_history, str(message.get("content", "")).strip(), partial_reply

    raise HTTPException(status_code=400, detail="未找到可继续的上一轮用户消息。")


def build_resume_message(last_user_message: str, partial_reply: str, explicit_partial: str) -> str:
    current_partial = explicit_partial.strip() or partial_reply.strip()
    if not current_partial:
        return last_user_message
    return (
        f"{last_user_message}\n\n"
        "你上一条回复在流式输出中断了。请直接从下面这段未完成内容之后继续，不要重复前面已经说过的话：\n"
        f"{current_partial}"
    )


def ensure_interview_started(candidate_state: dict[str, Any]) -> None:
    if not candidate_state.get("interview_started"):
        raise HTTPException(status_code=400, detail="请先开始面试。")
    if candidate_state.get("interview_finished"):
        raise HTTPException(status_code=400, detail="本轮面试已结束，请重新开始。")


def ensure_project_selected(candidate_state: dict[str, Any], expected_mode: str = "") -> None:
    # 没有任何项目/会话时，业务接口一律拒绝，引导用户先新建项目。
    if not candidate_state.get("project_id") or not candidate_state.get("conversation_id"):
        raise HTTPException(status_code=400, detail="请先新建项目并选择会话，再开始面试或问答。")
    # 项目按模式隔离后，问答和面试接口只能操作各自空间的会话。
    if expected_mode and candidate_state.get("project_mode") != expected_mode:
        mode_label = "问答" if expected_mode == "qa" else "模拟面试"
        raise HTTPException(status_code=400, detail=f"当前会话不属于{mode_label}空间，请先切换到对应模式。")


def persist_workspace_state(user: dict[str, Any], workspace: dict[str, Any]) -> None:
    save_workspace(user, workspace)


def require_named_value(name: str, field_name: str) -> str:
    normalized = (name or "").strip()
    if not normalized:
        raise HTTPException(status_code=400, detail=f"{field_name}不能为空。")
    return normalized


def set_workspace_active_selection(
    workspace: dict[str, Any],
    project: dict[str, Any],
    conversation_id: str = "",
) -> None:
    """同步全局激活项，并记住该模式最近使用的项目和会话。"""
    mode = str(project.get("mode") or "qa")
    workspace["active_project_id"] = project["id"]
    workspace["active_conversation_id"] = conversation_id
    workspace.setdefault("active_project_ids", {})[mode] = project["id"]
    workspace.setdefault("active_conversation_ids", {})[mode] = conversation_id


def activate_workspace_mode(workspace: dict[str, Any], mode: str) -> None:
    """把全局激活项切到指定模式最近使用的项目/会话，没有空间时清空。"""
    mode_projects = [
        project
        for project in workspace.get("projects", []) or []
        if str(project.get("mode") or "qa") == mode
    ]
    if not mode_projects:
        workspace["active_project_id"] = ""
        workspace["active_conversation_id"] = ""
        workspace.setdefault("active_project_ids", {})[mode] = ""
        workspace.setdefault("active_conversation_ids", {})[mode] = ""
        return

    mapped_project_id = str((workspace.get("active_project_ids") or {}).get(mode) or "")
    project = next((item for item in mode_projects if item["id"] == mapped_project_id), None)
    if not project:
        pinned_projects = [item for item in mode_projects if item.get("pinned")]
        project = (pinned_projects or mode_projects)[0]
    conversations = project.get("conversations") or []
    mapped_conversation_id = str((workspace.get("active_conversation_ids") or {}).get(mode) or "")
    conversation = next((item for item in conversations if item["id"] == mapped_conversation_id), None)
    if not conversation and conversations:
        conversation = conversations[0]
    set_workspace_active_selection(workspace, project, conversation["id"] if conversation else "")


def activate_project_and_first_conversation(workspace: dict[str, Any], project_id: str) -> None:
    project = get_project_by_id(workspace, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在。")
    mode = str(project.get("mode") or "qa")
    conversations = project.get("conversations") or []
    preferred_id = str((workspace.get("active_conversation_ids") or {}).get(mode) or "")
    conversation = next((item for item in conversations if item["id"] == preferred_id), None)
    if not conversation and conversations:
        conversation = conversations[0]
    set_workspace_active_selection(workspace, project, conversation["id"] if conversation else "")


def create_project_in_workspace(
    workspace: dict[str, Any],
    name: str,
    mode: str = "",
    role_name: str = "",
    company: str = "",
    city: str = "",
    jd_text: str = "",
) -> dict[str, Any]:
    project_name = require_named_value(name, "项目名称")
    project_mode = (mode or "").strip().lower()
    if not project_mode:
        # 旧客户端没有传模式时，按是否填写岗位信息推断，保持历史行为。
        has_interview_profile = any(str(value or "").strip() for value in (role_name, company, city, jd_text))
        project_mode = "interview" if has_interview_profile else "qa"
    if project_mode not in WORKSPACE_MODES:
        raise HTTPException(status_code=400, detail="不支持的项目空间类型。")
    now = datetime.now().isoformat()
    if project_mode == "interview":
        role_value = (role_name or "").strip() or UNSET_ROLE_NAME
        company_value = (company or "").strip()
        city_value = (city or "").strip()
        jd_value = (jd_text or "").strip()
    else:
        # 问答空间只保存项目名称，不承载岗位/简历等面试信息。
        role_value = UNSET_ROLE_NAME
        company_value = ""
        city_value = ""
        jd_value = ""
    conversation = {
        "id": os.urandom(8).hex(),
        "name": "默认会话",
        "pinned": False,
        "preferred_mode": project_mode,
        "created_at": now,
        "updated_at": now,
        "state": create_empty_candidate_state(),
    }
    project = {
        "id": os.urandom(8).hex(),
        "name": project_name,
        "mode": project_mode,
        "role_name": role_value,
        "company": company_value,
        "city": city_value,
        "jd_text": jd_value,
        "resume_text": "",
        "resume_filename": "",
        "pinned": False,
        "created_at": now,
        "updated_at": now,
        # 新项目自动带一个默认会话，创建后即可直接开始问答/面试。
        "conversations": [conversation],
    }
    workspace.setdefault("projects", []).append(project)
    set_workspace_active_selection(workspace, project, conversation["id"])
    return project


def create_conversation_in_project(workspace: dict[str, Any], project_id: str, name: str) -> dict[str, Any]:
    project = get_project_by_id(workspace, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在。")
    conversation_name = require_named_value(name, "会话名称")
    now = datetime.now().isoformat()
    conversation = {
        "id": os.urandom(8).hex(),
        "name": conversation_name,
        "pinned": False,
        # 会话模式在创建时确定并跟随项目，之后不再允许切换。
        "preferred_mode": str(project.get("mode") or "qa"),
        "created_at": now,
        "updated_at": now,
        "state": create_empty_candidate_state(),
    }
    project.setdefault("conversations", []).append(conversation)
    project["updated_at"] = now
    set_workspace_active_selection(workspace, project, conversation["id"])
    return conversation


def delete_project_from_workspace(workspace: dict[str, Any], project_id: str) -> None:
    projects = workspace.get("projects", []) or []
    project = next((item for item in projects if item.get("id") == project_id), None)
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在。")
    mode = str(project.get("mode") or "qa")
    mode_projects = [item for item in projects if str(item.get("mode") or "qa") == mode]
    if len(mode_projects) <= 1:
        raise HTTPException(status_code=400, detail="每种工作台模式至少需要保留一个项目。")
    workspace["projects"] = [item for item in projects if item.get("id") != project_id]
    # 清理指向被删项目的模式记录，被删项目是全局激活项时回退到同模式下一个项目。
    if (workspace.get("active_project_ids") or {}).get(mode) == project_id:
        workspace.setdefault("active_project_ids", {})[mode] = ""
        workspace.setdefault("active_conversation_ids", {})[mode] = ""
    if workspace.get("active_project_id") == project_id:
        activate_workspace_mode(workspace, mode)


def delete_conversation_from_workspace(workspace: dict[str, Any], conversation_id: str) -> None:
    active_project = None
    target_index = -1
    for project in workspace.get("projects", []):
        for index, conversation in enumerate(project.get("conversations", [])):
            if conversation.get("id") == conversation_id:
                active_project = project
                target_index = index
                break
        if active_project:
            break

    if not active_project or target_index < 0:
        raise HTTPException(status_code=404, detail="会话不存在。")
    if len(active_project.get("conversations", [])) <= 1:
        raise HTTPException(status_code=400, detail="每个项目至少需要保留一个会话。")

    active_project["conversations"].pop(target_index)
    active_project["updated_at"] = datetime.now().isoformat()
    mode = str(active_project.get("mode") or "qa")
    remaining_conversation_id = (
        active_project["conversations"][0]["id"] if active_project.get("conversations") else ""
    )
    # 删除当前激活会话时回退到同项目第一个会话；否则只修正按模式的最近记录。
    if workspace.get("active_conversation_id") == conversation_id:
        set_workspace_active_selection(workspace, active_project, remaining_conversation_id)
    elif (workspace.get("active_conversation_ids") or {}).get(mode) == conversation_id:
        workspace.setdefault("active_conversation_ids", {})[mode] = remaining_conversation_id


_service = None


_service_lock = threading.Lock()


def get_service():
    """Lazily initialize heavy LangChain/LangGraph model dependencies."""
    # 模型、Embedding、Chroma、LangGraph 初始化都比较重。
    # 如果应用启动时就初始化，可能导致启动很慢或数据库还没准备好。
    # 所以这里采用“懒加载”：第一次真正请求问答/面试时才创建服务实例。
    #
    # _service_lock 用于防止并发请求同时进来时重复创建多个 service。
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                from agent.interview_assistant_service import InterviewAssistantService

                _service = InterviewAssistantService()
    return _service


def iter_qa_chat_stream(service, message: str, history: list[dict], tool_context: dict[str, Any]):
    """Call the QA stream method while tolerating older service implementations.

    Some deployed copies may still expose qa_chat_stream(message, history). The
    current implementation accepts an extra tenant/tool context so RAG and tool
    calls can filter data by user and organization.
    """
    try:
        # 新版本 service 支持 tool_context，用于把 user_id、organization_id、resume_text
        # 传给工具调用和 RAG 检索，做数据隔离和上下文增强。
        yield from service.qa_chat_stream(message, history, tool_context)
    except TypeError as exc:
        if "qa_chat_stream" not in str(exc) or "positional arguments" not in str(exc):
            raise
        logger.warning("qa_chat_stream does not accept tool_context; falling back to legacy signature.")
        yield from service.qa_chat_stream(message, history)


def call_interview_chat_compat(
    service,
    message: str,
    history: list[dict],
    interview_state: dict,
    interview_questions: list,
    run_id: str | None = None,
):
    """Call interview_chat while remaining compatible with older service signatures."""
    # 兼容层：之前的 interview_chat 可能没有 run_id 参数。
    # 新版通过 run_id 把 Agent 节点事件写入 RunStore/Redis，前端才能展示执行过程。
    signature = inspect.signature(service.interview_chat)
    if "run_id" in signature.parameters:
        return service.interview_chat(message, history, interview_state, interview_questions, run_id)
    return service.interview_chat(message, history, interview_state, interview_questions)


role_manager = InterviewRoleManager()
