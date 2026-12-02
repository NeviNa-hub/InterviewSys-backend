from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from infrastructure.settings import platform_settings

try:
    # redis 是可选依赖：未安装时仅使用进程内缓存。
    import redis
except ImportError:
    redis = None


logger = logging.getLogger(__name__)


class TTLCache:
    """JSON 缓存：优先使用 Redis 多进程共享，Redis 不可用时退回进程内 TTL 缓存。"""

    _PRUNE_INTERVAL_SECONDS = 60

    def __init__(self) -> None:
        self._memory: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self._last_pruned = 0.0
        self._redis = None
        if redis is None or not platform_settings.redis_url:
            return
        try:
            client = redis.Redis.from_url(
                platform_settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1,
                socket_timeout=1,
            )
            client.ping()
        except (redis.RedisError, OSError, ValueError) as exc:
            logger.warning("Redis unavailable, using in-process cache: %s", exc)
            return
        self._redis = client

    @property
    def redis_enabled(self) -> bool:
        return self._redis is not None

    def get_json(self, key: str) -> Any | None:
        namespaced = f"cache:{key}"
        if self._redis is not None:
            try:
                raw = self._redis.get(namespaced)
            except (redis.RedisError, OSError):
                # Redis 暂时不可用时退回进程内缓存。
                pass
            else:
                if raw is None:
                    # Redis 可用时它是共享缓存的唯一来源：
                    # 未命中就返回 None，避免读取其他 worker 未失效的进程内旧值。
                    return None
                return self._loads(raw)
        with self._lock:
            entry = self._memory.get(namespaced)
            if entry is None:
                return None
            expires_at, raw = entry
            if expires_at < time.time():
                self._memory.pop(namespaced, None)
                return None
        return self._loads(raw)

    def set_json(self, key: str, value: Any, ttl_seconds: int = 300) -> None:
        namespaced = f"cache:{key}"
        ttl = max(1, int(ttl_seconds))
        raw = json.dumps(value, ensure_ascii=False, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(namespaced, ttl, raw)
            except (redis.RedisError, OSError):
                pass
        now = time.time()
        with self._lock:
            if now - self._last_pruned >= self._PRUNE_INTERVAL_SECONDS:
                self._prune_expired(now)
                self._last_pruned = now
            self._memory[namespaced] = (now + ttl, raw)

    def delete(self, key: str) -> None:
        namespaced = f"cache:{key}"
        if self._redis is not None:
            try:
                self._redis.delete(namespaced)
            except (redis.RedisError, OSError):
                pass
        with self._lock:
            self._memory.pop(namespaced, None)

    def _prune_expired(self, now: float) -> None:
        # 调用方必须持有 self._lock。
        for item_key, (expires_at, _) in list(self._memory.items()):
            if expires_at < now:
                self._memory.pop(item_key, None)

    @staticmethod
    def _loads(raw: str) -> Any | None:
        try:
            return json.loads(raw)
        except ValueError:
            return None


response_cache = TTLCache()
