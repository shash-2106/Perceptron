"""Run lifecycle: create a run, execute the graph in a background process, resume after approval."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from typing import Any

from langgraph.types import Command

from src.closed_loop.domains import PROJECT_ROOT, abspath, get_domain, pools, relpath
from src.closed_loop.graph import compiled, run_dir
from src.closed_loop.hardware import resolve_device
from src.closed_loop.store import Store

RECURSION_LIMIT = 200


def thread(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}


def create_run(store: Store, domain: str, image: str, overrides: dict | None = None) -> str:
    dom = get_domain(domain)
    ok, reason = dom.available()
    if not ok:
        raise ValueError(f"{dom.title} is unavailable: {reason}")
    if abspath(image) not in pools(domain)["probe"]:
        raise ValueError("Pick an image from the probe pool; held-out images are reserved for evaluation")
    if store.active_runs():
        raise ValueError("Another closed-loop run is in progress; wait for it to finish or reach approval")
    if any(r["status"] == "awaiting_approval" and r["domain"] == domain for r in store.list_runs(domain)):
        raise ValueError(f"A {dom.title} run is waiting for approval; approve or reject it first")
    config = {**dom.defaults, "seed": 0, **(overrides or {})}
    unknown = set(config) - set(dom.defaults) - {"seed", "benchmark_id"}
    if unknown:
        raise ValueError(f"Unknown run settings: {sorted(unknown)}")
    resolved_dev = resolve_device(config.get("device"))
    config["device"] = resolved_dev["device"] if config.get("device", "auto") != "auto" else "auto"
    run_id = f"{domain}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    parent = store.current_model(domain)["version"]
    store.create_run(run_id, domain, image, config, parent)
    return run_id


def launch(store: Store, run_id: str, command: str) -> int:
    log = run_dir(run_id) / "log.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log, "a", encoding="utf-8")
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
    process = subprocess.Popen([sys.executable, "-u", "-m", "src.closed_loop", command, "--run-id", run_id],
                               cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT, creationflags=flags,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    store.update_run(run_id, pid=process.pid, status="running" if command == "run" else "running")
    return process.pid


def reap_dead(store: Store) -> None:
    """Mark runs whose worker process disappeared (e.g. machine restart) as failed, never as finished."""
    import psutil

    for run in store.active_runs():
        if run["pid"] and not psutil.pid_exists(run["pid"]):
            store.update_run(run["run_id"], status="failed",
                             error="The worker process exited unexpectedly; see the run log")
            store.add_event(run["run_id"], "stage_failed", run["stage"], "Worker process exited unexpectedly")


def _invoke(store: Store, run_id: str, payload: Any) -> None:
    store.update_run(run_id, status="running", pid=os.getpid())
    try:
        with compiled(store) as graph:
            graph.invoke(payload, thread(run_id))
    except Exception as exc:
        store.update_run(run_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        store.add_event(run_id, "stage_failed", None, f"{type(exc).__name__}: {exc}")
        raise


def execute(run_id: str) -> None:
    store = Store()
    run = store.get_run(run_id)
    store.add_event(run_id, "run_started", None, f"Closed-loop run started on {run['image']}")
    _invoke(store, run_id, {"run_id": run_id, "domain": run["domain"], "image": run["image"],
                            "config": run["config"], "parent_model": run["parent_model"]})


def resume(run_id: str) -> None:
    store = Store()
    run = store.get_run(run_id)
    decision = (run["summary"] or {}).get("approval_decision")
    if not decision:
        raise ValueError("No approval decision recorded for this run")
    store.add_event(run_id, "run_resumed", "human_approval", "Resuming after review")
    _invoke(store, run_id, Command(resume=decision))


def record_decision(store: Store, run_id: str, approved: bool, reviewer: str, rejected: list[str]) -> None:
    run = store.get_run(run_id)
    if run is None or run["status"] != "awaiting_approval":
        raise ValueError("This run is not waiting for approval")
    if not reviewer.strip():
        raise ValueError("A reviewer name is required")
    store.merge_summary(run_id, approval_decision={"approved": approved, "reviewer": reviewer.strip(),
                                                   "rejected_case_ids": rejected})
