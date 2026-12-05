from core.task_queue import task_queue
from services.workspace_runtime import run_interview_start_job, run_interview_report_job
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from database import (
    init_platform_database,
)
from routers import (
    auth,
    base,
    history,
    interview,
    qa,
    resume,
    workspace,
)
from routers.knowledge import make_knowledge_router
from routers.platform import build_platform_router
from services.workspace_runtime import get_current_user
from utils.auth_store import init_db
from utils.logger_handler import logger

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
    task_queue.start({"start": run_interview_start_job, "report": run_interview_report_job})
    try:
        yield
    finally:
        task_queue.stop()


app = FastAPI(title="智能面试辅导系统 API", version="3.0.0", lifespan=lifespan)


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


app.include_router(build_platform_router(get_current_user))


app.include_router(make_knowledge_router(get_current_user))


@app.exception_handler(Exception)
async def unhandled_exception_handler(_, exc: Exception):
    # Detailed stack traces stay in server logs; the browser receives a stable,
    # non-sensitive message so API keys, SQL details or local paths are not leaked.
    logger.exception("Unhandled API exception", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "服务内部异常，请稍后重试。"})

app.include_router(base.router)
app.include_router(auth.router)
app.include_router(workspace.router)
app.include_router(qa.router)
app.include_router(resume.router)
app.include_router(interview.router)
app.include_router(history.router)
