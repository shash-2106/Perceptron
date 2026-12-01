#!/usr/bin/env python3
"""Phase 3 bounded targeted IDD-AW recovery experiment runner (durable & MPS-enabled)."""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_phase2 import _checkpoint_delta, _evaluate_benchmark, _strip_results, _ultralytics_clean_map
from src.closed_loop import evaluation, perception, training
from src.closed_loop.domains import label_classes, pools, relpath, source_group, split_images
from src.closed_loop.hardware import clear_device_cache, peak_memory_mb, resolve_device
from src.closed_loop.store import Store, sha256_file

PHASE3_ROOT = PROJECT_ROOT / "experiments" / "phase3"
CONFIGS_DIR = PHASE3_ROOT / "configs"
LOGS_DIR = PHASE3_ROOT / "logs"
METRICS_DIR = PHASE3_ROOT / "metrics"
RUNS_DIR = PHASE3_ROOT / "runs"
JOBS_FILE = PHASE3_ROOT / "jobs.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_jobs() -> dict[str, dict]:
    return json.loads(JOBS_FILE.read_text(encoding="utf-8")) if JOBS_FILE.is_file() else {}


def _save_jobs(jobs: dict[str, dict]) -> None:
    JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    JOBS_FILE.write_text(json.dumps(jobs, indent=2), encoding="utf-8")


def _diverse_idd_hard_cases(store: Store, device: str, out_dir: Path) -> list[dict]:
    """Sample probe images stratified across ALL driving sequences to avoid 1-2 sequence overfitting."""
    probe_imgs = [p for p in pools("idd")["probe"] if perception.ground_truth("idd", p)]
    by_seq: dict[str, list[Path]] = defaultdict(list)
    for p in probe_imgs:
        by_seq[source_group("idd", p)].append(p)
    # Round-robin across all sequences in probe
    selected: list[Path] = []
    seqs = sorted(by_seq.keys())
    idx = 0
    while len(selected) < 24:
        added = False
        for s in seqs:
            if idx < len(by_seq[s]):
                selected.append(by_seq[s][idx])
                added = True
                if len(selected) >= 24:
                    break
        if not added:
            break
        idx += 1

    conditions = ["fog", "rain", "low_light"]
    cases = []
    for i, src in enumerate(selected):
        truth = perception.ground_truth("idd", src)
        cond = conditions[i % len(conditions)]
        sev = 0.55 if i % 2 == 0 else 0.75
        seed = perception.derive_seed("phase3-idd", src.name, cond, sev)
        rec = perception.render_stress("idd", src, cond, sev, seed,
                                      out_dir / "hard_cases" / f"{src.stem}_{cond}_{int(sev*100)}.png")
        preds = perception.predict(store, "idd-base", PROJECT_ROOT / rec["image_path"], device=device)
        sc = perception.score(preds, truth)
        amb_idx = {a["annotation_index"] for a in rec.get("ambiguous_annotations", [])}
        failed_idx = {o["gt_index"] for o in sc["objects"] if o["status"] != "correct"}
        trusted = sorted(failed_idx - amb_idx)
        if trusted or sc["fp"] > 0:
            cases.append({
                "case_id": f"p3-{i:02d}-{cond}",
                "origin": "probe",
                "source_image": rec["source_image"],
                "condition": cond,
                "severity": rec["severity"],
                "seed": seed,
                "image_path": rec["image_path"],
                "sha256": rec["sha256"],
                "trusted_failures": trusted,
                "fp_count": int(sc["fp"]),
            })
    return cases


def _class_balanced_replay(n_target: int, seed: int = 42) -> list[Path]:
    """Select clean training replay ensuring rare classes (bus=4, truck=5, auto_rickshaw=6) are represented."""
    rng = random.Random(seed)
    train_pool = list(split_images("idd", "train"))
    by_class: dict[int, list[Path]] = defaultdict(list)
    for p in train_pool:
        for cid in label_classes("idd", p):
            by_class[cid].append(p)
    for cid in by_class:
        rng.shuffle(by_class[cid])

    chosen: list[Path] = []
    seen: set[Path] = set()
    # Prioritize rare classes first (4=bus, 6=auto_rickshaw, 5=truck, 2=rider, 1=motorcycle, 3=person, 0=car)
    order = [4, 6, 5, 2, 1, 3, 0]
    while len(chosen) < n_target:
        progressed = False
        for cid in order:
            while by_class[cid]:
                cand = by_class[cid].pop()
                if cand not in seen:
                    seen.add(cand)
                    chosen.append(cand)
                    progressed = True
                    break
            if len(chosen) >= n_target:
                break
        if not progressed:
            break
    return chosen


def _finetune_with_optional_bn_freeze(parent_ckpt: Path, data_cfg: Path, out_dir: Path, *, epochs: int,
                                      batch: int, lr0: float, freeze: int, device: str, bn_freeze: bool) -> tuple[Path, dict]:
    if not bn_freeze:
        tel: dict[str, Any] = {}
        w = training.finetune(parent_ckpt, data_cfg, out_dir, epochs=epochs, batch=batch, lr0=lr0,
                              seed=42, on_epoch=lambda _: None, freeze=freeze, device=device, telemetry_out=tel)
        return w, tel

    t0 = time.perf_counter()
    model = YOLO(str(parent_ckpt))
    steps = [0]

    def freeze_bn(trainer) -> None:
        for m in trainer.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False

    model.add_callback("on_train_epoch_start", freeze_bn)
    model.add_callback("on_train_batch_end", lambda _tr: steps.__setitem__(0, steps[0] + 1))
    model.train(data=str(data_cfg), epochs=epochs, imgsz=640, batch=batch, nbs=batch,
                device=device, workers=0, val=False, plots=False, project=str(out_dir), name="train",
                exist_ok=True, amp=False, optimizer="SGD", lr0=lr0, lrf=0.1, momentum=0.9,
                warmup_epochs=1, mosaic=0.0, close_mosaic=0, freeze=freeze or None, seed=42,
                deterministic=True, verbose=True)
    weights = out_dir / "train" / "weights" / "last.pt"
    tel = {
        "device": device, "actual_batch": batch, "nbs": batch, "optimizer": "SGD",
        "lr0": lr0, "freeze": freeze, "bn_freeze": True, "epochs": epochs,
        "optimizer_steps": steps[0], "runtime_seconds": round(time.perf_counter() - t0, 3),
        "peak_memory_mb": peak_memory_mb(device),
    }
    return weights, tel


def main() -> None:
    for d in (CONFIGS_DIR, LOGS_DIR, METRICS_DIR, RUNS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    device = resolve_device("mps")["device"]
    store = Store(PHASE3_ROOT / "phase3.db")
    store.ensure_base_model("idd")
    r0 = json.loads((PROJECT_ROOT / "experiments/phase2/metrics/IDD-R0.json").read_text(encoding="utf-8"))
    items = json.loads((PROJECT_ROOT / "experiments/phase2/manifests/phase2-idd-v1.json").read_text(encoding="utf-8"))["items"]
    cal_items = json.loads((PROJECT_ROOT / "experiments/phase2/manifests/phase2-idd-cal-v1.json").read_text(encoding="utf-8"))["items"]
    cal_val = list(pools("idd")["calibration"][:12])

    cases = _diverse_idd_hard_cases(store, device, RUNS_DIR / "hc_pool")
    hc_seqs = {source_group("idd", PROJECT_ROOT / c["source_image"]) for c in cases}
    print(f"Phase 3 diverse hard cases: {len(cases)} across {len(hc_seqs)} sequences")
    replay = _class_balanced_replay(max(48, len(cases) * 2), seed=42)

    experiments = [
        {"job_id": "IDD-P3-1", "epochs": 10, "batch": 8, "lr0": 0.002, "freeze": 10, "bn_freeze": False,
         "desc": "Diverse multi-seq HC + class-balanced replay (2:1), lr0=0.002, freeze=10"},
        {"job_id": "IDD-P3-2", "epochs": 10, "batch": 8, "lr0": 0.0005, "freeze": 10, "bn_freeze": False,
         "desc": "Diverse multi-seq HC + class-balanced replay (2:1), conservative lr0=0.0005, freeze=10"},
        {"job_id": "IDD-P3-3", "epochs": 10, "batch": 8, "lr0": 0.001, "freeze": 15, "bn_freeze": False,
         "desc": "Diverse multi-seq HC + class-balanced replay (2:1), lr0=0.001, freeze=15 (backbone+neck)"},
        {"job_id": "IDD-P3-4", "epochs": 10, "batch": 8, "lr0": 0.0005, "freeze": 15, "bn_freeze": True,
         "desc": "Diverse multi-seq HC + class-balanced replay (2:1), lr0=0.0005, freeze=15, BN frozen"},
    ]

    jobs = _load_jobs()
    for exp in experiments:
        jid = exp["job_id"]
        out_json = METRICS_DIR / f"{jid}.json"
        if jobs.get(jid, {}).get("status") == "completed" and out_json.is_file():
            print(f"[SKIP] {jid}")
            continue
        (CONFIGS_DIR / f"{jid}.json").write_text(json.dumps(exp, indent=2), encoding="utf-8")
        jobs[jid] = {"job_id": jid, "status": "running", "started_at": _now()}
        _save_jobs(jobs)
        try:
            rdir = RUNS_DIR / jid
            ds_info = training.write_dataset("idd", rdir / "dataset", cases, replay, val_images=cal_val)
            parent_ckpt = PROJECT_ROOT / store.get_model("idd-base")["path"]
            weights, tel = _finetune_with_optional_bn_freeze(
                parent_ckpt, ds_info["config"], rdir,
                epochs=exp["epochs"], batch=exp["batch"], lr0=exp["lr0"],
                freeze=exp["freeze"], device=device, bn_freeze=exp["bn_freeze"],
            )
            delta = _checkpoint_delta(parent_ckpt, weights)
            ver = f"idd-{jid.lower()}"
            store.register_model(ver, "idd", weights, "idd-base", jid, "candidate")

            fixed_ev = _evaluate_benchmark(store, ver, "idd", items, device=device)
            rec_all = evaluation.compare(r0["results"], fixed_ev["results"])
            gate_verdict = evaluation.gate(
                r0["summary"]["stressed"], fixed_ev["stressed"],
                r0["summary"]["clean"], fixed_ev["clean"],
                rec_all, before_items=r0["results"], after_items=fixed_ev["results"],
            )
            # Candidate-specific calibration on calibration partition ONLY
            cal_sw = perception.threshold_sweep(
                store, ver, "idd", cal_items,
                conf_thresholds=(0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50),
                nms_iou_thresholds=(0.30, 0.45, 0.60), device=device, partition="calibration",
            )
            cal_op = cal_sw["calibrated_operating_point"]
            cal_ev = _evaluate_benchmark(store, ver, "idd", items, device=device,
                                         conf=cal_op["conf"], iou=cal_op["nms_iou"])
            clean_map = _ultralytics_clean_map(weights, "idd", "heldout", device=device)

            res = {
                "job_id": jid,
                "description": exp["desc"],
                "domain": "idd",
                "model": ver,
                "checkpoint_path": relpath(weights),
                "checkpoint_sha256": sha256_file(weights),
                "dataset": {
                    "hard_cases": ds_info["hard_cases"],
                    "hard_case_sequences": len(hc_seqs),
                    "replay": ds_info["replay"],
                    "val_images": ds_info["val_images"],
                },
                "train_telemetry": tel,
                "parameter_delta": delta,
                "clean_ultralytics_map": clean_map,
                "fixed_eval": _strip_results(fixed_ev),
                "calibration_best_op": cal_op,
                "calibrated_eval": _strip_results(cal_ev),
                "recovery": rec_all["totals"],
                "gate": gate_verdict,
            }
            out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            jobs[jid].update({"status": "completed", "finished_at": _now(), "gate": gate_verdict["status"]})
            _save_jobs(jobs)
            print(f"[DONE] {jid}: stressed F1={fixed_ev['stressed']['f1']:.4f}, gate={gate_verdict['status']}")
        except Exception as exc:
            jobs[jid].update({"status": "failed", "error": str(exc)})
            _save_jobs(jobs)
            (LOGS_DIR / f"{jid}.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            clear_device_cache(device)


if __name__ == "__main__":
    main()
