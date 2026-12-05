"""持久化任务入队、重复提交和执行恢复的回归验证。"""
import json

from core.task_queue import TaskQueue


def test_persisted_task_resumes_after_consumer_exit(tmp_path):
    path = tmp_path / "tasks.db"
    producer = TaskQueue(path)
    producer.enqueue("run", "test", [7], {"status": "running"})
    producer.enqueue("run", "test", [8], {"status": "running"})
    # 模拟进程在领取任务后退出，新的消费者启动后应恢复任务。
    with producer.connect() as db:
        db.execute("UPDATE jobs SET status='running'")
    seen = []
    consumer = TaskQueue(path)

    def finish(value):
        seen.append(value)
        consumer.save("run", {"status": "completed", "result": value})
        consumer.stop_event.set()

    consumer.start({"test": finish})
    consumer.thread.join(timeout=5)
    assert not consumer.thread.is_alive()
    assert seen == [7]
    assert consumer.get("run") == {"status": "completed", "result": 7}
    assert not consumer.execute_next()


def test_completed_snapshot_is_not_executed_again(tmp_path):
    queue = TaskQueue(tmp_path / "tasks.db")
    queue.enqueue("done", "missing", [], {"status": "completed"})
    assert queue.execute_next()
    assert queue.get("done")["status"] == "completed"


def test_worker_recovers_after_process_is_killed(tmp_path):
    import subprocess
    import sys
    import time

    path = tmp_path / "jobs.db"
    marker = tmp_path / "started"
    queue = TaskQueue(path)
    queue.enqueue("restart", "test", [], {"status": "running"})
    program = """
import sys,time
from pathlib import Path
from core.task_queue import TaskQueue
queue = TaskQueue(sys.argv[1])
def hold():
    Path(sys.argv[2]).write_text('started')
    time.sleep(60)
queue.start({'test': hold})
queue.thread.join()
"""
    process = subprocess.Popen([sys.executable, "-c", program, str(path), str(marker)])
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists()
    finally:
        process.kill()
        process.wait(timeout=5)

    def complete():
        queue.save("restart", {"status": "completed"})
        queue.stop_event.set()

    queue.start({"test": complete})
    queue.thread.join(timeout=5)
    assert not queue.thread.is_alive()
    assert queue.get("restart")["status"] == "completed"
