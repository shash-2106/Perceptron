#!/usr/bin/env python3
"""Phase 4 Continual Learning: Data Scaling (25/50/100) + Teacher-Student KD on IDD-AW."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_phase2 import _checkpoint_delta, _evaluate_benchmark, _strip_results, _ultralytics_clean_map
from scripts.run_phase3 import _class_balanced_replay
from src.closed_loop import continual, evaluation, perception, training
from src.closed_loop.domains import label_classes, pools, relpath, source_group, split_images
from src.closed_loop.hardware import clear_device_cache, resolve_device
from src.closed_loop.store import Store, sha256_file

PHASE4_ROOT = PROJECT_ROOT / "experiments" / "phase4"
CONFIGS_DIR = PHASE4_ROOT / "configs"
LOGS_DIR = PHASE4_ROOT / "logs"
METRICS_DIR = PHASE4_ROOT / "metrics"
RUNS_DIR = PHASE4_ROOT / "runs"
JOBS_FILE = PHASE4_ROOT / "jobs.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_jobs() -> dict[str, dict]:
    return json.loads(JOBS_FILE.read_text(encoding="utf-8")) if JOBS_FILE.is_file() else {}


def _save_jobs(jobs: dict[str, dict]) -> None:
    JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    JOBS_FILE.write_text(json.dumps(jobs, indent=2), encoding="utf-8")


def _mine_diverse_hard_cases(store: Store, device: str, target_count: int = 100) -> list[dict]:
    """Mine verified hard cases from distinct driving sequences across eligible train + probe pools."""
    cache_file = PHASE4_ROOT / "mined_hard_cases_100.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    eligible = [p for p in (list(split_images("idd", "train")) + list(pools("idd")["probe"]))
                if perception.ground_truth("idd", p)]
    by_seq: dict[str, list[Path]] = defaultdict(list)
    for p in eligible:
        by_seq[source_group("idd", p)].append(p)

    # Round-robin across all 149 eligible sequences so every case comes from maximum sequence diversity
    ordered: list[Path] = []
    seqs = sorted(by_seq.keys())
    idx = 0
    while len(ordered) < target_count * 2:
        added = False
        for s in seqs:
            if idx < len(by_seq[s]):
                ordered.append(by_seq[s][idx])
                added = True
        if not added:
            break
        idx += 1

    conditions = ["fog", "rain", "low_light"]
    out_dir = RUNS_DIR / "hc_pool"
    cases: list[dict] = []
    for i, src in enumerate(ordered):
        if len(cases) >= target_count:
            break
        truth = perception.ground_truth("idd", src)
        cond = conditions[i % len(conditions)]
        sev = 0.55 if i % 2 == 0 else 0.75
        seed = perception.derive_seed("phase4-idd", src.name, cond, sev)
        rec = perception.render_stress("idd", src, cond, sev, seed,
                                      out_dir / f"{src.stem}_{cond}_{int(sev*100)}.png")
        preds = perception.predict(store, "idd-base", PROJECT_ROOT / rec["image_path"], device=device)
        sc = perception.score(preds, truth)
        amb_idx = {a["annotation_index"] for a in rec.get("ambiguous_annotations", [])}
        failed_idx = {o["gt_index"] for o in sc["objects"] if o["status"] != "correct"}
        trusted = sorted(failed_idx - amb_idx)
        if trusted or sc["fp"] > 0:
            cases.append({
                "case_id": f"p4-{len(cases):03d}-{cond}",
                "origin": "train_or_probe",
                "source_image": rec["source_image"],
                "source_group": source_group("idd", src),
                "condition": cond,
                "severity": rec["severity"],
                "seed": seed,
                "image_path": rec["image_path"],
                "sha256": rec["sha256"],
                "trusted_failures": trusted,
                "fp_count": int(sc["fp"]),
            })

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 IDD-AW scaling and KD experiments")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    for d in (CONFIGS_DIR, LOGS_DIR, METRICS_DIR, RUNS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)["device"]
    store = Store(PHASE4_ROOT / "phase4.db")
    store.ensure_base_model("idd")

    r0 = json.loads((PROJECT_ROOT / "experiments/phase2/metrics/IDD-R0.json").read_text(encoding="utf-8"))
    items = json.loads((PROJECT_ROOT / "experiments/phase2/manifests/phase2-idd-v1.json").read_text(encoding="utf-8"))["items"]
    cal_items = json.loads((PROJECT_ROOT / "experiments/phase2/manifests/phase2-idd-cal-v1.json").read_text(encoding="utf-8"))["items"]
    cal_val = list(pools("idd")["calibration"][:12])

    all_cases = _mine_diverse_hard_cases(store, device, target_count=100)
    print(f"Mined {len(all_cases)} hard cases across {len({c['source_group'] for c in all_cases})} sequences")

    # Ensure replay does not overlap with hard-case source images
    hc_sources_100 = {c["source_image"] for c in all_cases}
    full_replay = [p for p in _class_balanced_replay(250, seed=42) if relpath(p) not in hc_sources_100]

    experiments = [
        {"job_id": "IDD-P4-S25", "n_hc": 25, "n_rep": 25, "kd_weight": 0.0, "lr0": 0.001, "freeze": 10,
         "desc": "Scaling 25 HC + 25 class-balanced replay (Standard SGD)"},
        {"job_id": "IDD-P4-S50", "n_hc": 50, "n_rep": 50, "kd_weight": 0.0, "lr0": 0.001, "freeze": 10,
         "desc": "Scaling 50 HC + 50 class-balanced replay (Standard SGD)"},
        {"job_id": "IDD-P4-S100", "n_hc": 100, "n_rep": 100, "kd_weight": 0.0, "lr0": 0.001, "freeze": 10,
         "desc": "Scaling 100 HC + 100 class-balanced replay (Standard SGD)"},
        {"job_id": "IDD-P4-KD50", "n_hc": 50, "n_rep": 50, "kd_weight": 0.5, "lr0": 0.001, "freeze": 10,
         "desc": "Teacher-Student KD (w=0.5) on 50 HC + 50 replay"},
        {"job_id": "IDD-P4-KD100", "n_hc": 100, "n_rep": 100, "kd_weight": 0.5, "lr0": 0.001, "freeze": 10,
         "desc": "Teacher-Student KD (w=0.5) on 100 HC + 100 replay"},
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
            cases = all_cases[: exp["n_hc"]]
            replay = full_replay[: exp["n_rep"]]
            rdir = RUNS_DIR / jid
            ds_info = training.write_dataset("idd", rdir / "dataset", cases, replay, val_images=cal_val)
            parent_ckpt = PROJECT_ROOT / store.get_model("idd-base")["path"]
            weights, tel = continual.finetune_continual(
                parent_ckpt, ds_info["config"], rdir,
                epochs=10, batch=8, lr0=exp["lr0"], seed=42, freeze=exp["freeze"], device=device,
                teacher_checkpoint=parent_ckpt if exp["kd_weight"] > 0 else None,
                kd_weight=exp["kd_weight"], kd_conf_thresh=0.35,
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
                    "hard_case_sequences": len({c["source_group"] for c in cases}),
                    "replay": ds_info["replay"],
                    "replay_sequences": len({source_group("idd", p) for p in replay}),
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
            print(f"[DONE] {jid}: stressed F1={fixed_ev['stressed']['f1']:.4f}, "
                  f"clean F1={fixed_ev['clean']['f1']:.4f}, gate={gate_verdict['status']}")
        except Exception as exc:
            jobs[jid].update({"status": "failed", "error": str(exc)})
            _save_jobs(jobs)
            (LOGS_DIR / f"{jid}.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            clear_device_cache(device)


if __name__ == "__main__":
    main()
