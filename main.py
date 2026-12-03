import json
import os
import asyncio
import inspect
import threading
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent.agent_tools import get_city, get_weather
from agent.interview_role_manager import InterviewRoleManager
from infrastructure.cache import response_cache
from infrastructure.database import init_platform_database
from infrastructure.settings import platform_settings
from infrastructure.run_store import agent_run_store
from routers.platform import build_platform_router
from services.platform_service import (
    can_access_agent_run,
    create_interview_task,
    ensure_platform_user,
    finalize_interview_task,
    get_interview_template_profile,
    mark_interview_ended,
    list_configured_role_names,
    record_interview_answer,
    record_interview_question,
)
from utils.auth_store import (
    create_interview_record,
    create_session,
    create_user,
    delete_session,
    get_interview_record,
    get_user_by_session,
    init_db,
    list_interview_records,
    list_interview_records_page,
    update_interview_record,
    verify_user,
)
from utils.file_handler import extract_text_from_file, save_binary_file
from utils.langsmith_handler import (
    configure_langsmith,
    get_langsmith_settings_from_env,
    tracing_context_if_enabled,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path
from utils.user_history_store import (
    RESUME_SOURCE_CONVERSATION,
    RESUME_SOURCE_PROJECT,
    THEME_MODES,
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
from services.workspace_repository import load_workspace, save_workspace


# main.py 是整个后端 API 的入口文件。
# 你可以把它理解成：
# 1. 接收前端 HTTP 请求
# 2. 调用 service / utils / 存储层
# 3. 把结果重新组织成 JSON 再返回给前端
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


class RegisterPayload(BaseModel):
    display_name: str = Field(min_length=1, max_length=60)
    email: str
    password: str = Field(min_length=6, max_length=120)


class LoginPayload(BaseModel):
    email: str
    password: str = Field(min_length=6, max_length=120)


class LangSmithConfigPayload(BaseModel):
    enabled: bool = False
    api_key: str = ""
    project: str = "interview-coach-debug"


class CandidatePayload(BaseModel):
    user_id: str = ""


class QaMessagePayload(BaseModel):
    user_id: str = ""
    message: str = ""
    action: str = "send"
    partial_reply: str = ""


class InterviewStartPayload(BaseModel):
    user_id: str = ""
    role: str
    theme_mode: str = ""


class InterviewMessagePayload(BaseModel):
    user_id: str = ""
    message: str = ""
    action: str = "send"
    partial_reply: str = ""


class GenerateReportPayload(BaseModel):
    user_id: str = ""


class NamedWorkspacePayload(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ProjectWorkspacePayload(NamedWorkspacePayload):
    # None 表示旧客户端没有提交该字段，更新项目时保留原值。
    role_name: str | None = Field(default=None, max_length=120)
    company: str | None = Field(default=None, max_length=120)
    city: str | None = Field(default=None, max_length=80)
    jd_text: str | None = Field(default=None, max_length=20000)
    # 项目所属空间类型，只在创建时生效；旧客户端缺省时按岗位信息推断。
    mode: str | None = Field(default=None, max_length=16)


class ResumeClearPayload(CandidatePayload):
    scope: str = "conversation"


class WorkspacePreferencePayload(BaseModel):
    completed: bool = True


class ThemePreferencePayload(BaseModel):
    theme_mode: str = ""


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


# 面试启动（生成首个问题）和报告生成耗时较长（实测约 3 分钟 / 10 分钟），
# 统一改为“后台线程执行 + run_id 轮询”，HTTP 请求立即返回，避免网关或浏览器超时。
INTERVIEW_START_WORKFLOW = "interview_start"
INTERVIEW_REPORT_WORKFLOW = "interview_report"
# 重复点击时用该锁串行创建任务，避免并发请求产生两个重复后台任务。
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
            task_id = create_interview_task(profile, selected_role)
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


@asynccontextmanager
async def lifespan(_: FastAPI):
    # FastAPI 生命周期钩子：
    # 服务启动时会先执行 yield 之前的代码，服务关闭时执行 yield 之后的代码。
    # 当前项目在这里初始化数据库，确保 API 正式接收请求前数据层已经可用。
    # 只初始化当前选择的存储：正式模式使用 MySQL，
    # 未开启平台数据库时才创建本地 SQLite，保持轻量开发体验。
    try:
        if not init_platform_database():
            init_db()
    except Exception as exc:
        raise RuntimeError(
            "平台数据库连接失败。开发模式请设置 ENABLE_PLATFORM_DB=false；"
            "启用正式模式前请先启动 MySQL，并创建 DATABASE_URL 指定的数据库。"
        ) from exc
    yield


app = FastAPI(title="智能面试辅导系统 API", version="3.0.0", lifespan=lifespan)
# 允许前端开发服务（5268/5173）和后端托管页面（8000/8080）访问接口。
# CORS 是浏览器同源策略相关配置：
# 如果前端跑在 http://localhost:5268，后端跑在 http://127.0.0.1:8080，
# 协议/域名/端口有一个不同就属于跨域，需要后端明确允许。
# 额外部署的域名可通过 CORS_ORIGINS 环境变量追加（英文逗号分隔）。
_cors_origins = [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:5268",
    "http://127.0.0.1:5268",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
_cors_origins.extend(
    origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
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
app.include_router(build_platform_router(get_current_user))


# ------------------------------
# 基础页与初始化接口
# ------------------------------
@app.get("/")
def api_index():
    return {"docs": "/docs", "health": "/api/health"}


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


@app.get("/api/bootstrap")
def bootstrap(request: Request):
    # 前端初始化时最关键的接口：
    # 一次性返回 auth / candidate / workspace / weather / meta 等首屏所需数据。
    user = get_current_user(request, required=False)
    return build_app_payload(user)


# ------------------------------
# 认证接口
# ------------------------------
@app.post("/api/auth/register")
def register(payload: RegisterPayload):
    try:
        user = create_user(payload.email, payload.display_name, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    token = create_session(user["id"])
    response = JSONResponse(build_app_payload(user))
    set_session_cookie(response, token)
    return response


@app.post("/api/auth/login")
def login(payload: LoginPayload):
    user = verify_user(payload.email, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="账号或密码错误。")

    token = create_session(user["id"])
    response = JSONResponse(build_app_payload(user))
    set_session_cookie(response, token)
    return response


@app.post("/api/auth/logout")
def logout(request: Request):
    token = request.cookies.get(SESSION_COOKIE_NAME, "")
    delete_session(token)
    response = JSONResponse({"success": True})
    clear_session_cookie(response)
    return response


@app.get("/api/auth/me")
def get_me(request: Request):
    user = get_current_user(request)
    return build_user_profile(user)


# ------------------------------
# 工作台 / 项目 / 会话管理接口
# ------------------------------
@app.post("/api/candidate/load")
def load_candidate(request: Request, _: CandidatePayload):
    # 前端如果发现当前 candidate 还没准备好，会先调这个接口补齐当前会话状态。
    user = get_current_user(request)
    return build_app_payload(user)


@app.put("/api/preferences/theme")
def update_theme_preference(request: Request, payload: ThemePreferencePayload):
    # 主题模式是用户级偏好，持久化在工作区快照里，bootstrap 时随首屏返回。
    user = get_current_user(request)
    theme_mode = (payload.theme_mode or "").strip().lower()
    if theme_mode not in THEME_MODES:
        raise HTTPException(status_code=400, detail="不支持的主题模式。")
    workspace = get_workspace_state_for_user(user)
    workspace.setdefault("preferences", {})["theme_mode"] = theme_mode
    persist_workspace_state(user, workspace)
    return {"theme_mode": theme_mode}


@app.post("/api/workspace/onboarding")
def update_onboarding(request: Request, payload: WorkspacePreferencePayload):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    workspace["onboarding_completed"] = bool(payload.completed)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.post("/api/workspace/projects")
def create_project(request: Request, payload: ProjectWorkspacePayload):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    create_project_in_workspace(
        workspace,
        payload.name,
        mode=payload.mode or "",
        role_name=payload.role_name or "",
        company=payload.company or "",
        city=payload.city or "",
        jd_text=payload.jd_text or "",
    )
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.post("/api/workspace/modes/{workspace_mode}/activate")
def switch_workspace_mode(request: Request, workspace_mode: str):
    # 进入某个工作台模式时，把全局激活项切到该模式最近使用的项目/会话。
    # 该模式还没有任何项目时清空激活项，前端会展示新建空间引导。
    user = get_current_user(request)
    mode_name = (workspace_mode or "").strip().lower()
    if mode_name not in WORKSPACE_MODES:
        raise HTTPException(status_code=400, detail="不支持的工作台模式。")
    workspace = get_workspace_state_for_user(user)
    activate_workspace_mode(workspace, mode_name)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.put("/api/workspace/projects/{project_id}")
def update_project(request: Request, project_id: str, payload: ProjectWorkspacePayload):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    project = get_project_by_id(workspace, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在。")
    project["name"] = require_named_value(payload.name, "项目名称")
    if str(project.get("mode") or "qa") == "qa":
        # 问答空间只保留项目名称，忽略客户端携带的岗位字段。
        project["role_name"] = UNSET_ROLE_NAME
        project["company"] = ""
        project["city"] = ""
        project["jd_text"] = ""
    else:
        for field_name in ("role_name", "company", "city", "jd_text"):
            field_value = getattr(payload, field_name)
            if field_value is not None:
                project[field_name] = field_value.strip()
        if not project.get("role_name"):
            project["role_name"] = UNSET_ROLE_NAME
    project["updated_at"] = datetime.now().isoformat()
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.post("/api/workspace/projects/{project_id}/activate")
def activate_project(request: Request, project_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    activate_project_and_first_conversation(workspace, project_id)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.post("/api/workspace/projects/{project_id}/pin")
def pin_project(request: Request, project_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    project = get_project_by_id(workspace, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在。")
    project["pinned"] = not bool(project.get("pinned", False))
    project["updated_at"] = datetime.now().isoformat()
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.delete("/api/workspace/projects/{project_id}")
def delete_project(request: Request, project_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    delete_project_from_workspace(workspace, project_id)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.post("/api/workspace/projects/{project_id}/conversations")
def create_conversation(request: Request, project_id: str, payload: NamedWorkspacePayload):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    create_conversation_in_project(workspace, project_id, payload.name)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.put("/api/workspace/conversations/{conversation_id}")
def rename_conversation(request: Request, conversation_id: str, payload: NamedWorkspacePayload):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    conversation = get_conversation_by_id(workspace, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="会话不存在。")
    conversation["name"] = require_named_value(payload.name, "会话名称")
    conversation["updated_at"] = datetime.now().isoformat()
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.post("/api/workspace/conversations/{conversation_id}/activate")
def activate_conversation(request: Request, conversation_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    conversation = get_conversation_by_id(workspace, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="会话不存在。")
    for project in workspace.get("projects", []):
        if any(item.get("id") == conversation["id"] for item in project.get("conversations", [])):
            set_workspace_active_selection(workspace, project, conversation["id"])
            break
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.post("/api/workspace/conversations/{conversation_id}/pin")
def pin_conversation(request: Request, conversation_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    conversation = get_conversation_by_id(workspace, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="会话不存在。")
    conversation["pinned"] = not bool(conversation.get("pinned", False))
    conversation["updated_at"] = datetime.now().isoformat()
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.delete("/api/workspace/conversations/{conversation_id}")
def delete_conversation(request: Request, conversation_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    delete_conversation_from_workspace(workspace, conversation_id)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


# ------------------------------
# 配置 / 知识库 / 简历接口
# ------------------------------
@app.post("/api/qa/clear")
def clear_qa_history(request: Request, _: CandidatePayload):
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    candidate_state["qa_history"] = []
    persist_candidate_state(user, candidate_state)
    return {"candidate": candidate_state}


@app.post("/api/langsmith/config")
def update_langsmith_config(payload: LangSmithConfigPayload):
    enabled, status_message = configure_langsmith(
        enabled=payload.enabled,
        api_key=payload.api_key,
        project=payload.project,
    )
    return {
        "enabled": enabled,
        "project": (payload.project or "interview-coach-debug").strip() or "interview-coach-debug",
        "status_message": status_message,
    }


@app.get("/api/weather")
def get_weather_panel():
    return get_weather_snapshot()


from routers.knowledge import make_knowledge_router

app.include_router(make_knowledge_router(get_current_user))


@app.post("/api/resume/upload")
def upload_resume(request: Request, file: UploadFile = File(...), save_as_default: bool = Form(False)):
    # 默认只覆盖当前会话；用户显式勾选时才同步更新项目默认简历。
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    project = get_active_project(workspace)
    conversation = get_active_conversation(workspace)
    if not project or not conversation:
        raise HTTPException(status_code=400, detail="请先新建面试项目并选择会话。")
    if str(project.get("mode") or "qa") != "interview":
        raise HTTPException(status_code=400, detail="简历只在模拟面试空间中使用。")
    candidate_state = get_active_candidate_state(workspace)
    resume_dir = get_abs_path("data/uploaded_resumes")
    file_bytes = file.file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="上传的简历为空。")
    extension = os.path.splitext(file.filename or "")[1].lower()
    if extension not in ALLOWED_DOCUMENT_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"不支持的简历文件类型：{extension or '未知'}。")
    if len(file_bytes) > platform_settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"简历文件不能超过 {platform_settings.max_upload_mb} MB。")

    save_path = save_binary_file(file.filename or "resume.bin", file_bytes, resume_dir)
    resume_text = extract_text_from_file(save_path)
    resume_filename = os.path.basename(save_path)
    candidate_state["resume_text"] = resume_text
    candidate_state["resume_filename"] = resume_filename
    candidate_state["resume_source"] = RESUME_SOURCE_PROJECT if save_as_default else RESUME_SOURCE_CONVERSATION
    if save_as_default:
        project["resume_text"] = resume_text
        project["resume_filename"] = resume_filename
    update_active_candidate_state(workspace, candidate_state, conversation_id=conversation["id"])
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@app.post("/api/resume/clear")
def clear_resume(request: Request, payload: ResumeClearPayload):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    project = get_active_project(workspace)
    conversation = get_active_conversation(workspace)
    if not project or not conversation:
        raise HTTPException(status_code=400, detail="请先新建面试项目并选择会话。")
    if str(project.get("mode") or "qa") != "interview":
        raise HTTPException(status_code=400, detail="简历只在模拟面试空间中使用。")
    candidate_state = get_active_candidate_state(workspace)
    scope = (payload.scope or "conversation").strip().lower()
    if scope not in {RESUME_SOURCE_PROJECT, RESUME_SOURCE_CONVERSATION}:
        raise HTTPException(status_code=400, detail="不支持的简历清除范围。")

    if scope == RESUME_SOURCE_PROJECT:
        project["resume_text"] = ""
        project["resume_filename"] = ""
        if candidate_state.get("resume_source") != RESUME_SOURCE_CONVERSATION:
            candidate_state["resume_text"] = ""
            candidate_state["resume_filename"] = ""
            candidate_state["resume_source"] = RESUME_SOURCE_PROJECT
    else:
        # 移除会话覆盖后恢复继承项目默认简历，而不是把项目简历一起删掉。
        candidate_state["resume_source"] = RESUME_SOURCE_PROJECT
        candidate_state["resume_text"] = project.get("resume_text", "")
        candidate_state["resume_filename"] = project.get("resume_filename", "")
    update_active_candidate_state(workspace, candidate_state, conversation_id=conversation["id"])
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


# ------------------------------
# 模拟面试主流程接口
# ------------------------------
@app.post("/api/interview/start")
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


@app.get("/api/interview/start/status")
def get_interview_start_status(request: Request, run_id: str):
    # 轮询面试启动任务：running 时前端继续等待，completed 时返回最新 candidate。
    user = get_current_user(request)
    return build_interview_job_status(user, run_id, INTERVIEW_START_WORKFLOW)


@app.post("/api/interview/end")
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


@app.post("/api/interview/report")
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


@app.get("/api/interview/report/status")
def get_interview_report_status(request: Request, run_id: str):
    # 轮询报告生成任务：running 时前端继续等待，completed 时返回最新 candidate。
    user = get_current_user(request)
    return build_interview_job_status(user, run_id, INTERVIEW_REPORT_WORKFLOW)


@app.get("/api/interview/report/download")
def download_latest_report(request: Request):
    user = get_current_user(request)
    candidate_state = load_candidate_state_for_user(user)
    report_file = str(candidate_state.get("interview_report_file", "")).strip()
    if not report_file or not os.path.exists(report_file):
        raise HTTPException(status_code=404, detail="当前用户还没有可下载的报告文件。")
    return FileResponse(report_file, media_type="text/markdown; charset=utf-8", filename=os.path.basename(report_file))


@app.get("/api/history/interviews")
def get_history_records(request: Request, page: int = 1, page_size: int = 10, keyword: str = ""):
    # 历史记录按页返回，分页信息和总数都由后端计算；keyword 搜索也在后端过滤。
    user = get_current_user(request)
    return list_interview_records_page(user["id"], page, page_size, keyword=keyword)


# ------------------------------
# 历史记录与下载接口
# ------------------------------
@app.get("/api/history/interviews/{record_id}")
def get_history_record_detail(request: Request, record_id: int):
    user = get_current_user(request)
    record = get_interview_record(user["id"], record_id)
    if not record:
        raise HTTPException(status_code=404, detail="未找到该历史面试记录。")
    return {
        "record": {
            **record,
            "history": json.loads(record["history_json"] or "[]"),
            "interview_state": json.loads(record["interview_state_json"] or "{}"),
        }
    }


@app.get("/api/history/interviews/{record_id}/download")
def download_history_report(request: Request, record_id: int):
    user = get_current_user(request)
    record = get_interview_record(user["id"], record_id)
    if not record or not record.get("report_file") or not os.path.exists(record["report_file"]):
        raise HTTPException(status_code=404, detail="未找到该报告文件。")
    return FileResponse(
        record["report_file"],
        media_type="text/markdown; charset=utf-8",
        filename=os.path.basename(record["report_file"]),
    )


@app.get("/api/roles")
def get_role_options(request: Request):
    role_options = list(ROLE_OPTIONS)
    try:
        user = get_current_user(request)
        profile = ensure_platform_user(user)
        for role_name in list_configured_role_names(profile):
            if role_name not in role_options:
                role_options.append(role_name)
    except Exception as exc:
        logger.warning("Failed to load configured role options from /api/roles: %s", exc)
    return {"role_options": role_options, "role_dimensions": {role: role_manager.get_dimensions(role) for role in role_options}}


# ------------------------------
# 问答模式接口
# ------------------------------
@app.post("/api/qa/chat")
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


@app.post("/api/qa/chat/stream")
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


@app.post("/api/interview/message")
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


@app.post("/api/interview/message/stream")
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


@app.post("/api/interview/runs/{run_id}/recover")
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


@app.exception_handler(Exception)
async def unhandled_exception_handler(_, exc: Exception):
    # Detailed stack traces stay in server logs; the browser receives a stable,
    # non-sensitive message so API keys, SQL details or local paths are not leaked.
    logger.exception("Unhandled API exception", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "服务内部异常，请稍后重试。"})
