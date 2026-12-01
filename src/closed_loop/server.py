"""Local web server for the Perceptron website (stdlib only): static frontend + JSON API.

Long work (closed-loop runs) happens in background processes; the API only reads and writes
SQLite, so the page never blocks. Single-pass prediction runs inline (about a second on CPU).
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import socket
import subprocess
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from src.closed_loop import perception, runner
from src.closed_loop.domains import DOMAINS, PROJECT_ROOT, abspath, get_domain, label_classes, pools, relpath
from src.closed_loop.graph import STAGES, graph_structure, run_dir
from src.closed_loop.hardware import detect_hardware, resolve_device
from src.closed_loop.store import ROOT, Store

WEB = Path(__file__).resolve().parent / "web"
FILE_ROOTS = ("data/processed/", "artifacts/closed_loop/", "artifacts/physical_state/reports/")
STREAMLIT_PORT = 8501
store = Store()
_streamlit: subprocess.Popen | None = None
_default_device: str = "auto"


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------- helpers


def capture_tag(path: Path) -> str | None:
    match = re.match(r"([A-Z]+)_", path.name)
    return match.group(1).lower().replace("lowlight", "low light") if match else None


def image_entry(domain: str, path: Path) -> dict:
    names = get_domain(domain).class_names
    counts: dict[str, int] = {}
    for line in (path.parent.parent.parent / "labels" / path.parent.name / (path.stem + ".txt")).read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            name = names.get(int(line.split()[0]), "?")
            counts[name] = counts.get(name, 0) + 1
    return {"path": relpath(path), "url": f"/files/{relpath(path)}", "name": path.stem, "classes": counts,
            "objects": sum(counts.values()), "captured": capture_tag(path)}


def domain_info(key: str) -> dict:
    dom = get_domain(key)
    ok, reason = dom.available()
    info = {"key": key, "title": dom.title, "subtitle": dom.subtitle, "object_word": dom.object_word,
            "available": ok, "reason": reason, "caveat": dom.caveat,
            "conditions": [{"name": c.name, "label": c.label, "trainable": c.trainable, "note": c.note}
                           for c in dom.conditions]}
    if ok:
        current = store.current_model(key)
        info.update({"classes": list(dom.class_names.values()), "current_model": current["version"],
                     "models": [{"version": m["version"], "status": m["status"], "is_current": bool(m["is_current"]),
                                 "parent": m["parent"], "run_id": m["run_id"], "sha256": m["sha256"][:12]}
                                for m in store.models(key)],
                     "pool": {k: len(v) for k, v in pools(key).items()}, "defaults": dom.defaults})
    return info


def run_view(run: dict) -> dict:
    summary = run.get("summary") or {}
    cases = store.hard_cases(run_id=run["run_id"])
    return {**{k: run[k] for k in ("run_id", "domain", "image", "status", "stage", "config", "parent_model",
                                   "candidate_model", "error", "created_at", "updated_at")},
            "image_url": f"/files/{run['image']}", "image_name": Path(run["image"]).stem,
            "summary": {k: v for k, v in summary.items() if k != "approval_decision"},
            "cases": {"total": len(cases), "approved": sum(c["approval"] == "approved" for c in cases),
                      "rejected": sum(c["approval"] == "rejected" for c in cases),
                      "pending": sum(c["approval"] == "pending" for c in cases)}}


def case_view(case: dict) -> dict:
    return {**case, "image_url": f"/files/{case['image_path']}", "source_url": f"/files/{case['source_image']}"}


# --------------------------------------------------------------------------- API handlers


def api_predict(body: dict) -> dict:
    domain = body.get("domain")
    dom = get_domain(domain)
    image = abspath(body.get("image", ""))
    if image not in pools(domain)["probe"]:
        raise ApiError("Pick an image from the list (held-out images are reserved for evaluation)")
    version = body.get("model") or store.current_model(domain)["version"]
    model = store.get_model(version)
    if model is None or model["domain"] != domain:
        raise ApiError(f"Unknown {domain} model {version!r}")
    conf = float(body.get("conf", perception.CONF_THRESHOLD))
    if not 0.05 <= conf <= 0.95:
        raise ApiError("Confidence threshold must be between 0.05 and 0.95")
    device = body.get("device") or _default_device
    truth = perception.ground_truth(domain, image)

    def evaluate(path: Path) -> dict:
        predictions = perception.predict(store, version, path, conf, device=device)
        result = perception.score(predictions, truth)
        return {"url": f"/files/{relpath(path)}", "predictions": predictions, "objects": result["objects"],
                "metrics": perception.prf(result["tp"], result["fp"], result["fn"])}

    out = {"model": version, "conf": conf, "device": resolve_device(device)["device"],
           "ground_truth": truth, "original": evaluate(image), "stressed": None}
    condition = body.get("condition")
    if condition:
        dom.condition(condition)
        severity, seed = float(body.get("severity", 0.6)), int(body.get("seed", 0))
        key = hashlib.sha1(f"{domain}|{relpath(image)}|{condition}|{severity}|{seed}".encode()).hexdigest()[:16]
        record = perception.render_stress(domain, image, condition, severity, seed,
                                          ROOT / "singlepass" / f"{key}.png")
        out["stressed"] = {**evaluate(PROJECT_ROOT / record["image_path"]), "condition": condition,
                           "severity": record["severity"], "seed": seed,
                           "label_ambiguity_flag": record["label_ambiguity_flag"]}
    return out


def api_hard_cases(query: dict) -> dict:
    filters = {k: query.get(k) for k in ("domain", "condition", "approval", "failure_type", "run_id", "origin")}
    if query.get("severity"):
        low, high = {"low": (0, 0.4), "medium": (0.4, 0.7), "high": (0.7, 1.01)}[query["severity"]]
        filters.update(severity_min=low, severity_max=high)
    cases = store.hard_cases(**filters)
    page, size = int(query.get("page", 1)), int(query.get("size", 12))
    facets = store.hard_cases(domain=filters["domain"]) if filters["domain"] else store.hard_cases()
    return {"total": len(cases), "page": page, "size": size,
            "cases": [case_view(c) for c in cases[(page - 1) * size: page * size]],
            "facets": {"conditions": sorted({c["condition"] for c in facets}),
                       "failure_types": sorted({t for c in facets for t in c["failure_types"]}),
                       "runs": sorted({c["run_id"] for c in facets}, reverse=True)}}


def api_simulator() -> dict:
    root = PROJECT_ROOT / "artifacts" / "physical_state" / "reports" / "experiments"
    finished = sorted((p for p in root.iterdir() if (p / "results.json").is_file()), reverse=True) \
        if root.is_dir() else []
    experiments = []
    for path in finished:
        results = json.loads((path / "results.json").read_text(encoding="utf-8"))
        experiments.append({"id": path.name, "seeds": results["config"]["seeds"],
                            "environments": results["environments"], "finished_at": results["finished_at"],
                            "aggregate": results["aggregate"],
                            "round_curves": [{"seed": s["seed"], "curves": s["round_curves"]}
                                             for s in results["per_seed"]]})
    figures = sorted((PROJECT_ROOT / "artifacts/physical_state/reports/figures").glob("*_contact_sheet.png"))
    return {"experiments": experiments, "figures": [f"/files/{relpath(f)}" for f in figures],
            "streamlit": {"port": STREAMLIT_PORT, "running": port_open(STREAMLIT_PORT)}}


def api_research_experiments() -> dict:
    table_path = PROJECT_ROOT / "experiments" / "phase3" / "comparison_table.json"
    rows = json.loads(table_path.read_text(encoding="utf-8")) if table_path.is_file() else []
    p4_dir = PROJECT_ROOT / "experiments" / "phase4" / "metrics"
    p4_rows = []
    for jid in ("IDD-P4-S25", "IDD-P4-S50", "IDD-P4-S100", "IDD-P4-KD50", "IDD-P4-KD100"):
        p = p4_dir / f"{jid}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        fe = d["fixed_eval"]
        p4_rows.append({
            "job_id": jid, "domain": d["domain"], "model": d["model"], "description": d["description"],
            "clean_p": round(fe["clean"]["precision"], 4), "clean_r": round(fe["clean"]["recall"], 4),
            "clean_f1": round(fe["clean"]["f1"], 4),
            "stressed_p": round(fe["stressed"]["precision"], 4), "stressed_r": round(fe["stressed"]["recall"], 4),
            "stressed_f1": round(fe["stressed"]["f1"], 4),
            "recovered": d["recovery"]["recovered"], "newly_broken": d["recovery"]["newly_broken"],
            "kd_weight": d["train_telemetry"].get("kd_weight", 0.0),
            "gate_status": d["gate"]["status"], "reasons": d["gate"]["reasons"],
        })
    confirm_path = p4_dir / "IDD-P4-CONFIRM.json"
    confirm = json.loads(confirm_path.read_text(encoding="utf-8")) if confirm_path.is_file() else None
    parity_dir = PROJECT_ROOT / "experiments" / "phase4" / "parity_audit"
    parity_runs = []
    for fname, label in (
        ("repro_result.json", "controlled_reproduction"),
        ("autonomous_result.json", "autonomous_orchestrated_scratch"),
        ("multigen_result.json", "multigen_orchestrated_scratch"),
    ):
        fp = parity_dir / fname
        if fp.is_file():
            d = json.loads(fp.read_text(encoding="utf-8"))
            parity_runs.append({"source": label, **d})
    return {"phase2_3": rows, "phase4": p4_rows, "phase4_confirmation": confirm, "parity_audit": parity_runs}


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def launch_streamlit() -> dict:
    global _streamlit
    if not port_open(STREAMLIT_PORT):
        _streamlit = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "src/physical_state/dashboard/app.py", "--server.port",
             str(STREAMLIT_PORT), "--server.headless", "true"], cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return {"url": f"http://localhost:{STREAMLIT_PORT}", "started": True}


def route(method: str, path: str, query: dict, body: dict) -> tuple[int, dict]:
    runner.reap_dead(store)
    parts = [p for p in path.split("/") if p][1:]  # drop "api"
    if method == "GET" and parts == ["overview"]:
        active = store.active_runs() + [r for r in store.list_runs() if r["status"] == "awaiting_approval"]
        return 200, {"domains": [domain_info(k) for k in DOMAINS], "stages": [
            {"id": s, "label": label, "description": d} for s, label, d in STAGES],
            "active": [run_view(r) for r in active],
            "hardware": detect_hardware(),
            "default_device": resolve_device(_default_device)["device"]}
    if method == "GET" and parts == ["graph"]:
        return 200, graph_structure(store)
    if method == "GET" and parts == ["images"]:
        domain = query.get("domain", "idd")
        images = [image_entry(domain, p) for p in pools(domain)["probe"]]
        if query.get("class"):
            images = [i for i in images if query["class"] in i["classes"]]
        return 200, {"images": images}
    if method == "GET" and parts == ["annotations"]:
        domain, image = query.get("domain", ""), abspath(query.get("image", ""))
        if image not in pools(domain)["probe"]:
            raise ApiError("Unknown image")
        return 200, {"ground_truth": perception.ground_truth(domain, image)}
    if method == "POST" and parts == ["predict"]:
        return 200, api_predict(body)
    if parts and parts[0] == "runs":
        if method == "GET" and len(parts) == 1:
            return 200, {"runs": [run_view(r) for r in store.list_runs(query.get("domain"))]}
        if method == "POST" and len(parts) == 1:
            settings = dict(body.get("settings") or {})
            settings.setdefault("device", _default_device)
            run_id = runner.create_run(store, body.get("domain"), body.get("image", ""), settings)
            runner.launch(store, run_id, "run")
            return 201, {"run_id": run_id}
        run = store.get_run(parts[1]) if len(parts) > 1 else None
        if run is None:
            raise ApiError("Unknown run", 404)
        if method == "GET" and len(parts) == 2:
            return 200, run_view(run)
        if method == "GET" and parts[2:] == ["events"]:
            return 200, {"events": store.events(run["run_id"], int(query.get("after", 0)))}
        if method == "GET" and parts[2:] == ["cases"]:
            return 200, {"cases": [case_view(c) for c in store.hard_cases(run_id=run["run_id"])]}
        if method == "GET" and parts[2:] == ["log"]:
            log = run_dir(run["run_id"]) / "log.txt"
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.is_file() else []
            cleaned = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in lines]
            return 200, {"lines": cleaned[-int(query.get("lines", 200)):]}
        if method == "POST" and parts[2:] == ["review"]:
            runner.record_decision(store, run["run_id"], bool(body.get("approved")), str(body.get("reviewer", "")),
                                   list(body.get("rejected_case_ids") or []))
            runner.launch(store, run["run_id"], "resume")
            return 200, {"ok": True}
    if method == "GET" and parts == ["hard-cases"]:
        return 200, api_hard_cases(query)
    if method == "GET" and parts == ["research-experiments"]:
        return 200, api_research_experiments()
    if method == "GET" and parts == ["simulator"]:
        return 200, api_simulator()
    if method == "POST" and parts == ["simulator", "launch"]:
        return 200, launch_streamlit()
    raise ApiError("Not found", 404)


# --------------------------------------------------------------------------- HTTP


class Handler(BaseHTTPRequestHandler):
    server_version = "Perceptron/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quiet
        pass

    def send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path, cache: bool = True) -> None:
        if not path.is_file():
            self.send_json(404, {"error": "not found"})
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def handle_request(self, method: str) -> None:
        parsed = urlsplit(self.path)
        path = unquote(parsed.path)
        try:
            if path.startswith("/api/"):
                query = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
                body = {}
                if method == "POST":
                    length = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(length) or b"{}")
                status, payload = route(method, path, query, body)
                self.send_json(status, payload)
            elif path.startswith("/files/"):
                rel = path[len("/files/"):]
                if not rel.startswith(FILE_ROOTS):
                    raise ApiError("forbidden", 403)
                self.send_file(abspath(rel))
            elif method == "GET":
                target = (WEB / (path.lstrip("/") or "index.html")).resolve()
                if WEB not in target.parents and target != WEB / "index.html":
                    raise ApiError("forbidden", 403)
                self.send_file(target if target.is_file() else WEB / "index.html", cache=False)
            else:
                raise ApiError("Not found", 404)
        except ApiError as exc:
            self.send_json(exc.status, {"error": str(exc)})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        except Exception as exc:  # report, never hide
            traceback.print_exc()
            self.send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_GET(self) -> None:
        self.handle_request("GET")

    def do_POST(self) -> None:
        self.handle_request("POST")


def serve(host: str = "127.0.0.1", port: int = 8600, device: str = "auto") -> None:
    global _default_device
    _default_device = resolve_device(device)["device"] if device != "auto" else "auto"
    for key in DOMAINS:
        if get_domain(key).available()[0]:
            store.ensure_base_model(key)
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Perceptron is running at http://{host}:{port}  (device={resolve_device(_default_device)['device']}, Ctrl+C to stop)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
