import json
import os
import re
import uuid
from copy import deepcopy
from datetime import datetime
from typing import Any

from utils.path_tool import get_abs_path


USER_HISTORY_DIR = get_abs_path("data/user_histories")
UNSET_ROLE_NAME = "未设置岗位"
RESUME_SOURCE_PROJECT = "project"
RESUME_SOURCE_CONVERSATION = "conversation"
# 项目空间按工作台模式隔离：问答空间和面试空间互不共享项目和会话。
WORKSPACE_MODES = ("qa", "interview")
# 主题模式属于用户级偏好，跟随工作区快照持久化，换设备登录也能恢复。
THEME_MODES = ("serious", "light", "sprint")
DEFAULT_THEME_MODE = "serious"


def _normalize_user_id(user_id: str) -> str:
    # 把邮箱/用户名转成适合做文件名的格式。
    normalized = (user_id or "").strip()
    if not normalized:
        normalized = "guest"
    normalized = re.sub(r'[<>:"/\\|?*]', "_", normalized)
    normalized = re.sub(r"\s+", "_", normalized)
    return normalized


def _get_user_file(user_id: str) -> str:
    # 当前模块按“每个用户一个 JSON 文件”的方式保存工作台状态。
    os.makedirs(USER_HISTORY_DIR, exist_ok=True)
    safe_user_id = _normalize_user_id(user_id)
    return os.path.join(USER_HISTORY_DIR, f"{safe_user_id}.json")


def _now_iso() -> str:
    return datetime.now().isoformat()


def create_empty_candidate_state() -> dict[str, Any]:
    # 单个会话的核心业务状态：
    # 问答历史、面试历史、简历、报告、多 Agent 中间状态都放在这里。
    return {
        "interview_history": [],
        "qa_history": [],
        "interview_questions": [],
        "interview_started": False,
        "interview_finished": False,
        "interview_report": "",
        "interview_report_file": "",
        "latest_report_record_id": None,
        "resume_text": "",
        "resume_filename": "",
        "resume_source": RESUME_SOURCE_PROJECT,
        "interview_score": 0,
        # 面试启动/报告生成转为后台任务后，记录进行中的 run_id，重复点击可复用任务。
        "pending_start_run_id": "",
        "pending_report_run_id": "",
        # 多 Agent 的中间产物统一放在 interview_state 里，方便持久化和历史恢复。
        "interview_state": {
            "multi_agent": {
                "workflow_version": "multi_agent_v1",
                "resume_analysis": {},
                "route_history": [],
                "evaluations": [],
                "last_route": {},
                "last_evaluation": {},
                "last_report_meta": {},
            }
        },
    }


def _create_conversation(name: str = "默认会话", preferred_mode: str = "qa") -> dict[str, Any]:
    now = _now_iso()
    return {
        "id": uuid.uuid4().hex,
        "name": (name or "默认会话").strip(),
        "pinned": False,
        "preferred_mode": preferred_mode,
        "created_at": now,
        "updated_at": now,
        "state": create_empty_candidate_state(),
    }


def _create_project(name: str = "默认项目") -> dict[str, Any]:
    now = _now_iso()
    return {
        "id": uuid.uuid4().hex,
        "name": (name or "默认项目").strip(),
        "role_name": UNSET_ROLE_NAME,
        "company": "",
        "city": "",
        "jd_text": "",
        "resume_text": "",
        "resume_filename": "",
        "pinned": False,
        "created_at": now,
        "updated_at": now,
        "conversations": [_create_conversation()],
    }


def create_default_workspace_state() -> dict[str, Any]:
    # 不再自动造默认项目：用户必须先新建项目才能开始面试/问答。
    return {
        "workspace_version": 2,
        "onboarding_completed": False,
        "active_project_id": "",
        "active_conversation_id": "",
        # 按模式记录最近一次使用的项目和会话，切换模式时优先恢复。
        "active_project_ids": {mode: "" for mode in WORKSPACE_MODES},
        "active_conversation_ids": {mode: "" for mode in WORKSPACE_MODES},
        "preferences": {"theme_mode": DEFAULT_THEME_MODE},
        "projects": [],
    }


def _normalize_candidate_state(candidate_state: dict[str, Any] | None) -> dict[str, Any]:
    # 兼容旧数据：如果某些字段缺失，就按默认结构补齐。
    base = create_empty_candidate_state()
    data = deepcopy(candidate_state or {})
    # 旧会话只要已有简历，就保留为会话覆盖；空简历的旧会话改为继承项目默认值。
    if data.get("resume_source") not in {RESUME_SOURCE_PROJECT, RESUME_SOURCE_CONVERSATION}:
        has_legacy_resume = bool(data.get("resume_text") or data.get("resume_filename"))
        data["resume_source"] = RESUME_SOURCE_CONVERSATION if has_legacy_resume else RESUME_SOURCE_PROJECT
    for key, value in base.items():
        data.setdefault(key, value)
    return data


def _infer_project_role(conversations: list[dict[str, Any]]) -> str:
    # 旧项目没有岗位字段时，采用最近一次更新会话中的面试岗位快照。
    ordered_conversations = sorted(
        conversations,
        key=lambda item: str(item.get("updated_at") or ""),
        reverse=True,
    )
    for conversation in ordered_conversations:
        interview_state = conversation.get("state", {}).get("interview_state", {}) or {}
        role_name = str(interview_state.get("target_role") or interview_state.get("role_name") or "").strip()
        if role_name and role_name != UNSET_ROLE_NAME:
            return role_name
    return UNSET_ROLE_NAME


def _infer_project_mode(project_data: dict[str, Any], conversations: list[dict[str, Any]]) -> str:
    """旧项目没有 mode 字段时，根据岗位信息和面试内容推断它属于哪种空间。"""
    explicit_mode = str(project_data.get("mode") or "").strip().lower()
    if explicit_mode in WORKSPACE_MODES:
        return explicit_mode
    # 填写过岗位/公司/JD/简历的项目，或会话里出现过面试痕迹的项目，都视为面试空间。
    for field_name in ("role_name", "company", "city", "jd_text", "resume_text", "resume_filename"):
        value = str(project_data.get(field_name) or "").strip()
        if value and value != UNSET_ROLE_NAME:
            return "interview"
    for conversation in conversations:
        state = conversation.get("state") or {}
        interview_state = state.get("interview_state") or {}
        if (
            state.get("interview_started")
            or state.get("interview_finished")
            or state.get("interview_report")
            or state.get("interview_history")
            or str(interview_state.get("target_role") or "").strip()
        ):
            return "interview"
    return "qa"


def _normalize_preferences(raw_preferences: dict[str, Any] | None) -> dict[str, Any]:
    # 用户偏好单独归一化：旧工作区没有 preferences 字段时补默认主题。
    preferences = raw_preferences if isinstance(raw_preferences, dict) else {}
    theme_mode = str(preferences.get("theme_mode") or "").strip().lower()
    if theme_mode not in THEME_MODES:
        theme_mode = DEFAULT_THEME_MODE
    return {"theme_mode": theme_mode}


def normalize_workspace_state(raw_state: dict[str, Any] | None) -> dict[str, Any]:
    if not raw_state:
        return create_default_workspace_state()

    # 兼容旧版本：历史上一个用户只保存一份当前工作态（无 projects 字段）。
    # 不再自动造默认项目，把旧会话 state 保留在顶层，由前端引导用户归拢。
    if "projects" not in raw_state:
        workspace = create_default_workspace_state()
        workspace["legacy_candidate_state"] = _normalize_candidate_state(raw_state)
        workspace["preferences"] = _normalize_preferences(raw_state.get("preferences"))
        return workspace

    workspace = {
        "workspace_version": int(raw_state.get("workspace_version", 2)),
        "onboarding_completed": bool(raw_state.get("onboarding_completed", False)),
        "active_project_id": str(raw_state.get("active_project_id", "")).strip(),
        "active_conversation_id": str(raw_state.get("active_conversation_id", "")).strip(),
        "active_project_ids": {},
        "active_conversation_ids": {},
        "preferences": _normalize_preferences(raw_state.get("preferences")),
        "projects": [],
    }

    for project_data in raw_state.get("projects", []) or []:
        now = _now_iso()
        project = {
            "id": str(project_data.get("id") or uuid.uuid4().hex),
            "name": str(project_data.get("name") or "未命名项目").strip() or "未命名项目",
            "mode": "",
            "role_name": str(project_data.get("role_name") or "").strip(),
            "company": str(project_data.get("company") or "").strip(),
            "city": str(project_data.get("city") or "").strip(),
            "jd_text": str(project_data.get("jd_text") or "").strip(),
            "resume_text": str(project_data.get("resume_text") or ""),
            "resume_filename": str(project_data.get("resume_filename") or ""),
            "pinned": bool(project_data.get("pinned", False)),
            "created_at": str(project_data.get("created_at") or now),
            "updated_at": str(project_data.get("updated_at") or now),
            "conversations": [],
        }

        for conversation_data in project_data.get("conversations", []) or []:
            conversation = {
                "id": str(conversation_data.get("id") or uuid.uuid4().hex),
                "name": str(conversation_data.get("name") or "未命名会话").strip() or "未命名会话",
                "pinned": bool(conversation_data.get("pinned", False)),
                "preferred_mode": str(conversation_data.get("preferred_mode") or "qa"),
                "created_at": str(conversation_data.get("created_at") or now),
                "updated_at": str(conversation_data.get("updated_at") or now),
                "state": _normalize_candidate_state(conversation_data.get("state")),
            }
            project["conversations"].append(conversation)

        project["mode"] = _infer_project_mode(project_data, project["conversations"])
        # 会话模式在创建时确定并跟随项目，旧数据里的历史偏好统一纠正。
        for conversation in project["conversations"]:
            conversation["preferred_mode"] = project["mode"]
        if project["mode"] == "qa":
            # 问答空间不承载岗位/简历等面试信息，归一化时直接清空。
            project["role_name"] = UNSET_ROLE_NAME
            project["company"] = ""
            project["city"] = ""
            project["jd_text"] = ""
            project["resume_text"] = ""
            project["resume_filename"] = ""
        elif not project["role_name"]:
            project["role_name"] = _infer_project_role(project["conversations"])
        workspace["projects"].append(project)

    # 没有项目就直接返回空结构，由前端引导用户新建。
    if not workspace["projects"]:
        return workspace

    project_map = {project["id"]: project for project in workspace["projects"]}
    raw_project_ids = raw_state.get("active_project_ids") or {}
    raw_conversation_ids = raw_state.get("active_conversation_ids") or {}
    for mode in WORKSPACE_MODES:
        mapped_project = project_map.get(str(raw_project_ids.get(mode) or "").strip() if isinstance(raw_project_ids, dict) else "")
        if not mapped_project or mapped_project.get("mode") != mode:
            continue
        workspace["active_project_ids"][mode] = mapped_project["id"]
        mapped_conversation_id = str(raw_conversation_ids.get(mode) or "").strip() if isinstance(raw_conversation_ids, dict) else ""
        if any(conversation["id"] == mapped_conversation_id for conversation in mapped_project["conversations"]):
            workspace["active_conversation_ids"][mode] = mapped_conversation_id

    # 全局激活项必须指向真实存在的项目/会话，并同步回对应模式的最近选择。
    active_project = project_map.get(workspace["active_project_id"])
    if not active_project:
        workspace["active_project_id"] = ""
        workspace["active_conversation_id"] = ""
        return workspace
    mode = active_project["mode"]
    workspace["active_project_ids"][mode] = active_project["id"]
    if any(conversation["id"] == workspace["active_conversation_id"] for conversation in active_project["conversations"]):
        workspace["active_conversation_ids"][mode] = workspace["active_conversation_id"]
    else:
        workspace["active_conversation_id"] = ""
    return workspace


def get_theme_mode(workspace: dict[str, Any] | None) -> str:
    # 统一读取主题偏好；未登录或旧数据缺失时回退默认主题。
    preferences = (workspace or {}).get("preferences") or {}
    theme_mode = str(preferences.get("theme_mode") or "").strip().lower()
    return theme_mode if theme_mode in THEME_MODES else DEFAULT_THEME_MODE


def load_user_state(user_id: str) -> dict[str, Any]:
    # 从磁盘读取当前用户的完整工作台状态。
    file_path = _get_user_file(user_id)
    if not os.path.exists(file_path):
        # 首次访问必须立即落盘：否则每次请求都会生成新的随机会话 ID，
        # 前端再拿上一版 ID 调用 activate/pin/新建会话等接口时就会 404。
        workspace = create_default_workspace_state()
        save_user_state(user_id, workspace)
        return workspace

    with open(file_path, "r", encoding="utf-8") as file:
        raw_state = json.load(file)
    return normalize_workspace_state(raw_state)


def save_user_state(user_id: str, state: dict[str, Any]) -> None:
    # 把当前用户完整 workspace 持久化到 JSON 文件。
    file_path = _get_user_file(user_id)
    payload = normalize_workspace_state(state)
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def get_project_by_id(workspace: dict[str, Any], project_id: str) -> dict[str, Any] | None:
    for project in workspace.get("projects", []) or []:
        if project.get("id") == project_id:
            return project
    return None


def get_conversation_by_id(workspace: dict[str, Any], conversation_id: str) -> dict[str, Any] | None:
    for project in workspace.get("projects", []) or []:
        for conversation in project.get("conversations", []) or []:
            if conversation.get("id") == conversation_id:
                return conversation
    return None


def get_active_project(workspace: dict[str, Any]) -> dict[str, Any] | None:
    # 只返回全局激活的项目，不再兜底到第一个项目：
    # 项目按模式隔离后，兜底会把另一种模式的项目误当成当前空间。
    project_id = str(workspace.get("active_project_id") or "").strip()
    if not project_id:
        return None
    return get_project_by_id(workspace, project_id)


def get_active_conversation(workspace: dict[str, Any]) -> dict[str, Any] | None:
    # 获取当前正在查看的会话；没有显式激活的会话时返回 None。
    conversation_id = str(workspace.get("active_conversation_id") or "").strip()
    if not conversation_id:
        return None
    return get_conversation_by_id(workspace, conversation_id)


def get_active_candidate_state(workspace: dict[str, Any]) -> dict[str, Any]:
    conversation = get_active_conversation(workspace)
    if not conversation:
        return create_empty_candidate_state()
    return conversation["state"]


def resolve_candidate_state(project: dict[str, Any], conversation: dict[str, Any]) -> dict[str, Any]:
    """返回会话业务状态，并按来源解析项目默认简历或会话覆盖简历。"""
    state = _normalize_candidate_state(conversation.get("state"))
    if state.get("resume_source") != RESUME_SOURCE_CONVERSATION:
        state["resume_text"] = str(project.get("resume_text") or "")
        state["resume_filename"] = str(project.get("resume_filename") or "")
        state["resume_source"] = RESUME_SOURCE_PROJECT
    state["project_resume_filename"] = str(project.get("resume_filename") or "")
    return state


def update_active_candidate_state(workspace: dict[str, Any], state: dict[str, Any], conversation_id: str | None = None) -> dict[str, Any]:
    # 流式请求可能在另一个标签页切换会话后才完成，按发起时的会话保存。
    if conversation_id:
        for project in workspace["projects"]:
            conversation = next((item for item in project["conversations"] if item["id"] == conversation_id), None)
            if conversation:
                break
        else:
            raise ValueError("原会话已删除，无法保存回复。")
    else:
        project = get_active_project(workspace)
        conversation = get_active_conversation(workspace)
    conversation["state"] = _normalize_candidate_state(state)
    conversation["updated_at"] = _now_iso()
    project["updated_at"] = conversation["updated_at"]
    return workspace


def list_workspace_projects(workspace: dict[str, Any]) -> list[dict[str, Any]]:
    # 给前端侧边栏返回轻量摘要数据，不把完整聊天历史全部带出去。
    def keep_manual_order_with_pinned_first(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pinned_items = [item for item in items if bool(item.get("pinned", False))]
        normal_items = [item for item in items if not bool(item.get("pinned", False))]
        return pinned_items + normal_items

    project_summaries: list[dict[str, Any]] = []
    for project in keep_manual_order_with_pinned_first(workspace.get("projects", []) or []):
        conversations = []
        for conversation in keep_manual_order_with_pinned_first(project.get("conversations", []) or []):
            state = conversation.get("state", {})
            conversations.append(
                {
                    "id": conversation["id"],
                    "name": conversation["name"],
                    "pinned": bool(conversation.get("pinned", False)),
                    "preferred_mode": conversation.get("preferred_mode", "qa"),
                    "created_at": conversation.get("created_at", ""),
                    "updated_at": conversation.get("updated_at", ""),
                    "qa_count": len(state.get("qa_history", []) or []),
                    "interview_count": len(state.get("interview_history", []) or []),
                    # 面试场次状态供空间栏与下拉列表展示，避免用户只看到会编号名称。
                    "interview_started": bool(state.get("interview_started", False)),
                    "interview_finished": bool(state.get("interview_finished", False)),
                    "interview_score": int(state.get("interview_score") or 0),
                }
            )

        scored_conversations = [
            conversation
            for conversation in project.get("conversations", []) or []
            if conversation.get("state", {}).get("interview_finished")
            or conversation.get("state", {}).get("latest_report_record_id")
        ]
        scored_conversations.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
        latest_score = None
        if scored_conversations:
            latest_score = int(scored_conversations[0].get("state", {}).get("interview_score", 0) or 0)

        project_summaries.append(
            {
                "id": project["id"],
                "name": project["name"],
                "mode": project.get("mode", "qa"),
                "role_name": project.get("role_name") or UNSET_ROLE_NAME,
                "company": project.get("company", ""),
                "city": project.get("city", ""),
                "jd_text": project.get("jd_text", ""),
                "resume_filename": project.get("resume_filename", ""),
                "latest_score": latest_score,
                "pinned": bool(project.get("pinned", False)),
                "created_at": project.get("created_at", ""),
                "updated_at": project.get("updated_at", ""),
                "conversation_count": len(project.get("conversations", []) or []),
                "conversations": conversations,
            }
        )

    return project_summaries
