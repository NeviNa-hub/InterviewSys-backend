from contextlib import contextmanager
import json
from typing import Any, Iterator
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from core.settings import platform_settings
from models import Base

_engine = None
_session_factory = None


def platform_database_enabled() -> bool:
    # 是否启用正式平台数据库由环境变量控制：
    # ENABLE_PLATFORM_DB=true 且 DATABASE_URL 不为空时，才走 MySQL。
    return bool(platform_settings.enable_platform_db and platform_settings.database_url)


def get_engine():
    # SQLAlchemy Engine 可以理解成“数据库连接工厂”。
    # pool_pre_ping=True 会在连接复用前先探活，减少 MySQL 空闲连接断开导致的报错。
    global _engine, _session_factory
    if not platform_database_enabled():
        return None
    if _engine is None:
        _engine = create_engine(platform_settings.database_url, pool_pre_ping=True, future=True)
        _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def init_platform_database() -> bool:
    # create_all 会根据上面的 ORM 模型创建缺失的数据表。
    # 真实生产项目更推荐 Alembic 迁移；这里保留 create_all 方便开发环境快速启动。
    engine = get_engine()
    if engine is None:
        return False
    Base.metadata.create_all(engine)
    return True


@contextmanager
def platform_session() -> Iterator[Any]:
    # 数据库会话上下文：
    # - 正常执行：commit 提交事务。
    # - 出现异常：rollback 回滚，避免写入半截数据。
    # - 最后一定 close，释放连接。
    if get_engine() is None or _session_factory is None:
        raise RuntimeError("Platform database is disabled. Configure DATABASE_URL and ENABLE_PLATFORM_DB=true.")
    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def json_safe(value: Any) -> Any:
    """Normalize Pydantic/SQLAlchemy payloads before storing in JSON columns."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))
