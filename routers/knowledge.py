from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from infrastructure.database import KnowledgeDocument, KnowledgeFolder, platform_database_enabled, platform_session
from infrastructure.settings import platform_settings
from services.platform_service import ensure_platform_user
from utils.file_handler import extract_text_from_file, get_file_md5_hex
from utils.path_tool import get_abs_path


class FolderInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)


@lru_cache
def local_engine():
    path = Path(get_abs_path("data/knowledge_catalog.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine("sqlite:///" + path.as_posix())
    for table in (KnowledgeFolder.__table__, KnowledgeDocument.__table__):
        table.create(engine, checkfirst=True)
    return engine


@contextmanager
def catalog():
    if platform_database_enabled():
        with platform_session() as db:
            yield db
    else:
        with Session(local_engine()) as db, db.begin():
            yield db


def owned(db, model, key, owner):
    item = db.get(model, key)
    if item is None or item.owner_user_id != owner:
        raise HTTPException(404, "记录不存在")
    return item


def delete_document_chunks(store, where):
    # 当前 LangChain Chroma 适配器只将 ids 传给底层集合。
    vector_ids = store.vector_store.get(where=where, include=[])["ids"]
    if vector_ids:
        store.vector_store.delete(ids=vector_ids)


def original(doc):
    path = Path((doc.metadata_json or {}).get("source_path", "")).resolve()
    root = Path(get_abs_path("data/uploaded_knowledge")).resolve()
    if root not in path.parents or not path.is_file() or get_file_md5_hex(str(path)) != doc.checksum:
        raise HTTPException(410, "原文件已缺失或曾被覆盖，请重新上传")
    return path


def make_knowledge_router(current_user):
    router = APIRouter(prefix="/api/knowledge")

    def actor(request: Request):
        user = current_user(request)
        profile = ensure_platform_user(user)
        return int(profile.get("platform_user_id") or user["id"]), user["email"], profile

    @router.get("/library")
    def library(account=Depends(actor)):
        owner = account[0]

        def file_size(doc):
            # 前端文件卡需要展示大小；原文件缺失时返回 None，由前端省略。
            try:
                path = Path((doc.metadata_json or {}).get("source_path", ""))
                return path.stat().st_size if path.is_file() else None
            except OSError:
                return None

        with catalog() as db:
            folders = db.scalars(select(KnowledgeFolder).where(KnowledgeFolder.owner_user_id == owner)).all()
            docs = db.scalars(select(KnowledgeDocument).where(KnowledgeDocument.owner_user_id == owner).order_by(KnowledgeDocument.id.desc())).all()
            return {"folders": [{"id": 0, "name": "默认文件夹"}] + [{"id": f.id, "name": f.name} for f in folders],
                    "files": [{"id": d.id, "name": d.filename, "folder": (d.metadata_json or {}).get("folder", 0), "size": file_size(d)} for d in docs]}

    @router.post("/folders")
    def create_folder(payload: FolderInput, account=Depends(actor)):
        name = payload.name.strip()
        if not name:
            raise HTTPException(400, "请输入文件夹名称")
        with catalog() as db:
            folder = KnowledgeFolder(name=name, owner_user_id=account[0])
            db.add(folder)
            db.flush()
            return {"id": folder.id, "name": name}

    @router.delete("/folders/{key}")
    def delete_folder(key: int, account=Depends(actor)):
        with catalog() as db:
            folder = owned(db, KnowledgeFolder, key, account[0])
            docs = db.scalars(select(KnowledgeDocument).where(KnowledgeDocument.owner_user_id == account[0]))
            if any((doc.metadata_json or {}).get("folder") == key for doc in docs):
                raise HTTPException(409, "请先删除文件夹内的文件")
            db.delete(folder)
        return {"deleted": True}

    @router.post("/import")
    def upload(folder: int = 0, files: list[UploadFile] = File(...), account=Depends(actor)):
        from rag.vector_store import VectorStoreService
        owner, email, profile = account
        root = Path(get_abs_path("data/uploaded_knowledge"))
        store = VectorStoreService()
        saved = []
        for file in files:
            name = Path((file.filename or "").replace("\\", "/")).name
            if Path(name).suffix.lower() not in {".pdf", ".docx", ".txt", ".md"} or len(name) > 255:
                raise HTTPException(400, f"不支持的文件名：{name}")
            data = file.file.read(platform_settings.max_upload_mb * 1024**2 + 1)
            if not data or len(data) > platform_settings.max_upload_mb * 1024**2:
                raise HTTPException(400, f"{name} 为空或超过上传限制")
            key = uuid4().hex
            path = root / key / name
            try:
                with catalog() as db:
                    if folder:
                        owned(db, KnowledgeFolder, folder, owner)
                    path.parent.mkdir(parents=True)
                    path.write_bytes(data)
                    org = profile.get("organization_id") or ""
                    context = {"document_key": key, "user_id": email, "organization_id": org,
                               "visibility": "organization" if org and profile.get("role") in {"admin", "interviewer"} else "private"}
                    result = store.load_document(paths=[str(path)], metadata_context=context)
                    if not result or not result[0].get("chunk_count"):
                        raise HTTPException(422, f"{name} 无法解析或索引失败")
                    db.add(KnowledgeDocument(owner_user_id=owner, organization_id=org or None, filename=name,
                           checksum=result[0]["checksum"], chunk_count=result[0]["chunk_count"],
                           metadata_json={"source_path": str(path), "document_key": key, "folder": folder}))
                saved.append(name)
            except Exception:
                if path.is_file():
                    delete_document_chunks(store, {"document_key": key})
                    path.unlink(missing_ok=True)
                raise
        return {"count": len(saved), "names": saved}

    @router.get("/files/{key}")
    def preview(key: int, account=Depends(actor)):
        with catalog() as db:
            doc = owned(db, KnowledgeDocument, key, account[0])
            return {"name": doc.filename, "text": extract_text_from_file(str(original(doc)))}

    @router.get("/files/{key}/download")
    def download(key: int, account=Depends(actor)):
        with catalog() as db:
            doc = owned(db, KnowledgeDocument, key, account[0])
            return FileResponse(original(doc), filename=doc.filename)

    @router.delete("/files/{key}")
    def delete_file(key: int, account=Depends(actor)):
        from rag.vector_store import VectorStoreService
        with catalog() as db:
            doc = owned(db, KnowledgeDocument, key, account[0])
            meta = doc.metadata_json or {}
            token = meta.get("document_key")
            where = {"document_key": token} if token else {"$and": [{"file_md5": doc.checksum}, {"user_id": account[1]}]}
            delete_document_chunks(VectorStoreService(), where)
            if token:
                path = Path(get_abs_path("data/uploaded_knowledge")) / token / Path(doc.filename).name
                path.unlink(missing_ok=True)
            db.delete(doc)
        return {"deleted": True}

    return router
