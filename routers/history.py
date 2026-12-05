import json
import os
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from services.workspace_runtime import get_current_user
from utils.auth_store import get_interview_record, list_interview_records_page

router = APIRouter()


@router.get("/api/history/interviews")
def get_history_records(request: Request, page: int = 1, page_size: int = 10, keyword: str = ""):
    # 历史记录按页返回，分页信息和总数都由后端计算；keyword 搜索也在后端过滤。
    user = get_current_user(request)
    return list_interview_records_page(user["id"], page, page_size, keyword=keyword)


@router.get("/api/history/interviews/{record_id}")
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


@router.get("/api/history/interviews/{record_id}/download")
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
