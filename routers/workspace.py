from datetime import datetime
from fastapi import APIRouter, HTTPException, Request
from schemas.requests import (
    CandidatePayload,
    NamedWorkspacePayload,
    ProjectWorkspacePayload,
    ThemePreferencePayload,
    WorkspacePreferencePayload,
)
from services.workspace_runtime import (
    activate_project_and_first_conversation,
    activate_workspace_mode,
    build_app_payload,
    create_conversation_in_project,
    create_project_in_workspace,
    delete_conversation_from_workspace,
    delete_project_from_workspace,
    get_current_user,
    get_workspace_state_for_user,
    persist_workspace_state,
    require_named_value,
    set_workspace_active_selection,
)
from utils.user_history_store import (
    THEME_MODES,
    UNSET_ROLE_NAME,
    WORKSPACE_MODES,
    get_conversation_by_id,
    get_project_by_id,
)

router = APIRouter()


@router.post("/api/candidate/load")
def load_candidate(request: Request, _: CandidatePayload):
    # 前端如果发现当前 candidate 还没准备好，会先调这个接口补齐当前会话状态。
    user = get_current_user(request)
    return build_app_payload(user)


@router.put("/api/preferences/theme")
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


@router.post("/api/workspace/onboarding")
def update_onboarding(request: Request, payload: WorkspacePreferencePayload):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    workspace["onboarding_completed"] = bool(payload.completed)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@router.post("/api/workspace/projects")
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


@router.post("/api/workspace/modes/{workspace_mode}/activate")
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


@router.put("/api/workspace/projects/{project_id}")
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


@router.post("/api/workspace/projects/{project_id}/activate")
def activate_project(request: Request, project_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    activate_project_and_first_conversation(workspace, project_id)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@router.post("/api/workspace/projects/{project_id}/pin")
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


@router.delete("/api/workspace/projects/{project_id}")
def delete_project(request: Request, project_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    delete_project_from_workspace(workspace, project_id)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@router.post("/api/workspace/projects/{project_id}/conversations")
def create_conversation(request: Request, project_id: str, payload: NamedWorkspacePayload):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    create_conversation_in_project(workspace, project_id, payload.name)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)


@router.put("/api/workspace/conversations/{conversation_id}")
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


@router.post("/api/workspace/conversations/{conversation_id}/activate")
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


@router.post("/api/workspace/conversations/{conversation_id}/pin")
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


@router.delete("/api/workspace/conversations/{conversation_id}")
def delete_conversation(request: Request, conversation_id: str):
    user = get_current_user(request)
    workspace = get_workspace_state_for_user(user)
    delete_conversation_from_workspace(workspace, conversation_id)
    persist_workspace_state(user, workspace)
    return build_app_payload(user)
