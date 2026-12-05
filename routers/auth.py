from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from schemas.requests import LoginPayload, RegisterPayload
from services.workspace_runtime import (
    SESSION_COOKIE_NAME,
    build_app_payload,
    build_user_profile,
    clear_session_cookie,
    get_current_user,
    set_session_cookie,
)
from utils.auth_store import (
    create_session,
    create_user,
    delete_session,
    verify_user,
)

router = APIRouter()


@router.post("/api/auth/register")
def register(payload: RegisterPayload):
    try:
        user = create_user(payload.email, payload.display_name, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    token = create_session(user["id"])
    response = JSONResponse(build_app_payload(user))
    set_session_cookie(response, token)
    return response


@router.post("/api/auth/login")
def login(payload: LoginPayload):
    user = verify_user(payload.email, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="账号或密码错误。")

    token = create_session(user["id"])
    response = JSONResponse(build_app_payload(user))
    set_session_cookie(response, token)
    return response


@router.post("/api/auth/logout")
def logout(request: Request):
    token = request.cookies.get(SESSION_COOKIE_NAME, "")
    delete_session(token)
    response = JSONResponse({"success": True})
    clear_session_cookie(response)
    return response


@router.get("/api/auth/me")
def get_me(request: Request):
    user = get_current_user(request)
    return build_user_profile(user)
