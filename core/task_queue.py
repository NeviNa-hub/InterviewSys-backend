"""本机持久化任务队列，单个消费者持有文件锁并恢复中断任务。"""
import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from utils.path_tool import get_abs_path

logger = logging.getLogger(__name__)


class TaskQueue:
    def __init__(self, path=None):
        self.path = Path(path or get_abs_path("data/tasks.db"))
        self.stop_event = threading.Event()
        self.thread = None
        self.handlers = {}

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path, timeout=30) as db:
            db.row_factory = sqlite3.Row
            db.execute("CREATE TABLE IF NOT EXISTS jobs (run_id TEXT PRIMARY KEY, kind TEXT NOT NULL, args TEXT NOT NULL, status TEXT NOT NULL, snapshot TEXT NOT NULL)")
            yield db

    def enqueue(self, run_id, kind, args, snapshot):
        """提交任务时持久化参数和初始运行状态，run_id 保证重复提交不入队。"""
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO jobs VALUES (?, ?, ?, 'queued', ?)",
                       (run_id, kind, json.dumps(args, ensure_ascii=False), json.dumps(snapshot, ensure_ascii=False)))

    def get(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT snapshot FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        return json.loads(row["snapshot"]) if row else None

    def save(self, run_id, snapshot):
        with self.connect() as db:
            db.execute("UPDATE jobs SET snapshot=? WHERE run_id=?",
                       (json.dumps(snapshot, ensure_ascii=False, default=str), run_id))

    def start(self, handlers):
        if self.thread and self.thread.is_alive():
            return
        self.handlers = handlers
        self.stop_event.clear()
        self.thread = threading.Thread(target=self.consume, name="interview-task-worker", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)

    def consume(self):
        # 操作系统在进程退出时释放文件锁，防止多个 Uvicorn 进程重复消费。
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a+b") as lock:
            lock.write(b"0")
            lock.flush()
            while not self.stop_event.is_set():
                try:
                    lock.seek(0)
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    self.stop_event.wait(1)
            else:
                return
            try:
                with self.connect() as db:
                    db.execute("UPDATE jobs SET status='queued' WHERE status='running'")
                while not self.stop_event.is_set():
                    try:
                        if not self.execute_next():
                            self.stop_event.wait(1)
                    except Exception:
                        logger.exception("Persistent task worker failed")
                        self.stop_event.wait(2)
            finally:
                lock.seek(0)
                if os.name == "nt":
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def execute_next(self):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1").fetchone()
            if row is None:
                return False
            db.execute("UPDATE jobs SET status='running' WHERE run_id=?", (row["run_id"],))
        snapshot = json.loads(row["snapshot"])
        try:
            if snapshot.get("status") not in {"completed", "failed", "cancelled"}:
                self.handlers[row["kind"]](*json.loads(row["args"]))
        except Exception:
            logger.exception("Task %s failed", row["run_id"])
            snapshot.update(status="failed", error="任务执行失败，请稍后重试。")
            self.save(row["run_id"], snapshot)
        with self.connect() as db:
            db.execute("UPDATE jobs SET status='finished' WHERE run_id=?", (row["run_id"],))
        return True


task_queue = TaskQueue()
