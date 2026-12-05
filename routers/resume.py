import os
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from core.settings import platform_settings
from schemas.requests import ResumeClearPayload
from services.workspace_runtime import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    build_app_payload,
    get_current_user,
    get_workspace_state_for_user,
    persist_workspace_state,
)
from utils.file_handler import extract_text_from_file, save_binary_file
from utils.path_tool import get_abs_path
from utils.user_history_store import (
    RESUME_SOURCE_CONVERSATION,
    RESUME_SOURCE_PROJECT,
    get_active_candidate_state,
    get_active_conversation,
    get_active_project,
    update_active_candidate_state,
)

router = APIRouter()


@router.post("/api/resume/upload")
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


@router.post("/api/resume/clear")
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
