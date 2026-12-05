from fastapi import APIRouter, Request
from schemas.requests import LangSmithConfigPayload
from services.platform_service import ensure_platform_user, list_configured_role_names
from services.workspace_runtime import (
    ROLE_OPTIONS,
    build_app_payload,
    get_current_user,
    get_weather_snapshot,
    role_manager,
)
from utils.langsmith_handler import configure_langsmith
from utils.logger_handler import logger

router = APIRouter()


@router.get("/")
def api_index():
    return {"docs": "/docs", "health": "/api/health"}


@router.get("/api/health")
def health_check():
    return {"status": "ok"}


@router.get("/api/bootstrap")
def bootstrap(request: Request):
    # 前端初始化时最关键的接口：
    # 一次性返回 auth / candidate / workspace / weather / meta 等首屏所需数据。
    user = get_current_user(request, required=False)
    return build_app_payload(user)


@router.post("/api/langsmith/config")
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


@router.get("/api/weather")
def get_weather_panel():
    return get_weather_snapshot()


@router.get("/api/roles")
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
