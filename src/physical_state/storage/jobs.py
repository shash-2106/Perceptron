"""Background jobs: long CLI commands launched from the dashboard as separate processes.

Each job has a directory with ``job.json`` (command, pid, start time), ``log.txt``
(stdout/stderr) and ``status.json`` (written by the CLI itself on start and
finish). The dashboard therefore shows real process state, not a simulated
progress bar, and keeps working across browser reloads.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from src.physical_state.core.config import PROJECT_ROOT


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def write_status(job_dir: str | Path | None, state: str, **extra: Any) -> None:
    """Called by the CLI process itself."""
    if not job_dir:
        return
    path = Path(job_dir) / "status.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    current.update({"state": state, "updated_at": _now(), "pid": os.getpid(), **extra})
    _write_json(path, current)


class JobManager:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def start(self, kind: str, cli_args: list[str], *, label: str) -> str:
        job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{kind}-{uuid.uuid4().hex[:6]}"
        job_dir = self.root / job_id
        job_dir.mkdir(parents=True)
        # --job-dir belongs to the main parser, so it must precede the sub-command.
        command = [sys.executable, "-u", "-m", "src.physical_state", "--job-dir", str(job_dir), *cli_args]
        log = open(job_dir / "log.txt", "w", encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=flags, env=env)
        _write_json(job_dir / "job.json", {"job_id": job_id, "kind": kind, "label": label, "command": command,
                                           "pid": process.pid, "started_at": _now()})
        _write_json(job_dir / "status.json", {"state": "starting", "updated_at": _now(), "pid": process.pid})
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        job_dir = self.root / job_id
        if not (job_dir / "job.json").is_file():
            return None
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        status_path = job_dir / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        state = status.get("state", "unknown")
        if state in ("starting", "running") and not self._alive(job["pid"]):
            state = "failed" if state == "running" or status.get("exit_code") is None else state
            status.setdefault("error", "Process ended without reporting completion (crashed or was killed).")
        return {**job, **status, "state": state, "dir": str(job_dir)}

    def list(self, kind: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        jobs = []
        for directory in sorted(self.root.iterdir(), reverse=True):
            if directory.is_dir():
                job = self.get(directory.name)
                if job and (kind is None or job["kind"] == kind):
                    jobs.append(job)
            if len(jobs) >= limit:
                break
        return jobs

    def active(self, kind: str | None = None) -> list[dict[str, Any]]:
        return [job for job in self.list(kind) if job["state"] in ("starting", "running")]

    def log_tail(self, job_id: str, lines: int = 40) -> str:
        path = self.root / job_id / "log.txt"
        if not path.is_file():
            return ""
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(text[-lines:])

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or not self._alive(job["pid"]):
            return False
        process = psutil.Process(job["pid"])
        for child in process.children(recursive=True):
            child.kill()
        process.kill()
        write_status(self.root / job_id, "cancelled", exit_code=-1, finished_at=_now())
        return True

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            process = psutil.Process(pid)
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            return False
