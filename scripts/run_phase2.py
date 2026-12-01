#!/usr/bin/env python3
"""Durable, resumable Phase 2 experimental validation runner for IDD-AW and DeepPCB."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from langgraph.types import Command

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.closed_loop import evaluation, perception, runner, training
from src.closed_loop.domains import (
    get_domain,
    label_classes,
    label_path,
    partitions,
    pools,
    relpath,
    source_group,
    split_images,
)
from src.closed_loop.graph import compiled
from src.closed_loop.hardware import clear_device_cache, detect_hardware, peak_memory_mb, resolve_device
from src.closed_loop.store import Store, sha256_file

PHASE2_ROOT = PROJECT_ROOT / "experiments" / "phase2"
CONFIGS_DIR = PHASE2_ROOT / "configs"
MANIFESTS_DIR = PHASE2_ROOT / "manifests"
LOGS_DIR = PHASE2_ROOT / "logs"
METRICS_DIR = PHASE2_ROOT / "metrics"
RUNS_DIR = PHASE2_ROOT / "runs"
JOBS_FILE = PHASE2_ROOT / "jobs.json"
LOCK_FILE = PHASE2_ROOT / "runner.lock"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_jobs() -> dict[str, dict]:
    if JOBS_FILE.is_file():
        return json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    return {}


def _save_jobs(jobs: dict[str, dict]) -> None:
    JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    JOBS_FILE.write_text(json.dumps(jobs, indent=2), encoding="utf-8")


def _acquire_lock() -> None:
    if LOCK_FILE.is_file():
        try:
            pid = int(LOCK_FILE.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            raise RuntimeError(f"Another Phase 2 runner is active (PID {pid})")
        except ProcessLookupError:
            pass
        except ValueError:
            pass
    LOCK_FILE.write_text(str(os.getpid()), encoding="utf-8")


def _release_lock() -> None:
    LOCK_FILE.unlink(missing_ok=True)


def _validate_artifact(path: Path, required_keys: tuple[str, ...]) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return all(k in data and data[k] is not None for k in required_keys)
    except Exception:
        return False


def _run_job(job_id: str, config: dict, expected_artifact: Path, required_keys: tuple[str, ...], fn) -> dict:
    jobs = _load_jobs()
    existing = jobs.get(job_id)
    if existing and existing.get("status") == "completed" and _validate_artifact(expected_artifact, required_keys):
        print(f"[SKIP] {job_id} already completed and validated ({expected_artifact.name})")
        return json.loads(expected_artifact.read_text(encoding="utf-8"))

    (CONFIGS_DIR / f"{job_id}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "pid": os.getpid(),
        "started_at": _now(),
        "expected_artifact": str(expected_artifact.relative_to(PROJECT_ROOT)),
    }
    _save_jobs(jobs)
    log_path = LOGS_DIR / f"{job_id}.log"
    t0 = time.perf_counter()
    try:
        result = fn()
        expected_artifact.parent.mkdir(parents=True, exist_ok=True)
        expected_artifact.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if not _validate_artifact(expected_artifact, required_keys):
            raise RuntimeError(f"Artifact validation failed for {expected_artifact}")
        dt = round(time.perf_counter() - t0, 2)
        jobs[job_id].update({"status": "completed", "finished_at": _now(), "runtime_seconds": dt})
        _save_jobs(jobs)
        log_path.write_text(f"COMPLETED {job_id} in {dt}s\n", encoding="utf-8")
        print(f"[DONE] {job_id} in {dt}s -> {expected_artifact.relative_to(PROJECT_ROOT)}")
        return result
    except Exception as exc:
        dt = round(time.perf_counter() - t0, 2)
        tb = traceback.format_exc()
        log_path.write_text(tb, encoding="utf-8")
        jobs[job_id].update({"status": "failed", "finished_at": _now(), "runtime_seconds": dt, "error": str(exc)})
        _save_jobs(jobs)
        print(f"[FAIL] {job_id} in {dt}s: {exc}")
        raise
    finally:
        clear_device_cache(config.get("device"))


# --------------------------------------------------------------------------- Helpers


def _checkpoint_delta(before_path: Path, after_path: Path) -> dict[str, Any]:
    raw_b = torch.load(before_path, map_location="cpu", weights_only=False)
    raw_a = torch.load(after_path, map_location="cpu", weights_only=False)
    b = (raw_b.get("model") or raw_b.get("ema")).state_dict()
    a = (raw_a.get("model") or raw_a.get("ema")).state_dict()
    weight_l2_sq = 0.0
    bn_l2_sq = 0.0
    changed_tensors = 0
    total_tensors = 0
    for k in b:
        if k not in a:
            continue
        tb, ta = b[k].float(), a[k].float()
        if tb.shape != ta.shape:
            continue
        total_tensors += 1
        diff = float(torch.sum((ta - tb) ** 2).item())
        if diff > 0.0:
            changed_tensors += 1
        if "running_mean" in k or "running_var" in k:
            bn_l2_sq += diff
        elif tb.ndim >= 1:
            weight_l2_sq += diff
    return {
        "total_tensors": total_tensors,
        "changed_tensors": changed_tensors,
        "weight_l2_delta": round(math.sqrt(weight_l2_sq), 6),
        "batchnorm_stat_l2_delta": round(math.sqrt(bn_l2_sq), 6),
    }


def _evaluate_benchmark(store: Store, version: str, domain: str, items: list[dict], device: str,
                        conf: float = perception.CONF_THRESHOLD, iou: float = perception.NMS_IOU_THRESHOLD) -> dict:
    truth_cache: dict[str, list] = {}
    results: list[dict] = []
    latencies_ms: list[float] = []
    conf_tp: list[float] = []
    conf_fp: list[float] = []
    by_group: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    by_severity: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])

    for item in items:
        src = item["source_image"]
        if src not in truth_cache:
            truth_cache[src] = perception.ground_truth(domain, PROJECT_ROOT / src)
        t0 = time.perf_counter()
        preds = perception.predict(store, version, PROJECT_ROOT / item["image_path"], conf=conf, iou=iou, device=device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        sc = perception.score(preds, truth_cache[src])
        fp_indices = {fp["pred_index"] for fp in sc["fp_details"]}
        for pi, p in enumerate(preds):
            (conf_fp if pi in fp_indices else conf_tp).append(float(p["confidence"]))
        results.append({"item": item, "score": sc, "n_predictions": len(preds)})
        grp = item.get("source_group") or source_group(domain, PROJECT_ROOT / src)
        by_group[grp][0] += sc["tp"]
        by_group[grp][1] += sc["fp"]
        by_group[grp][2] += sc["fn"]
        sev = float(item.get("severity") or 0.0)
        sband = "clean" if not item.get("condition") else ("low" if sev < 0.4 else ("medium" if sev < 0.7 else "high"))
        by_severity[sband][0] += sc["tp"]
        by_severity[sband][1] += sc["fp"]
        by_severity[sband][2] += sc["fn"]

    stressed, clean = evaluation.split_sets(results)
    agg_all = perception.aggregate(results)
    agg_stressed = perception.aggregate(stressed)
    agg_clean = perception.aggregate(clean)
    fp_diag = perception.aggregate_fp_diagnostics(results)

    def _conf_summary(vals: list[float]) -> dict:
        if not vals:
            return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
        s = sorted(vals)
        return {
            "count": len(s),
            "mean": round(statistics.mean(s), 4),
            "median": round(statistics.median(s), 4),
            "p10": round(s[max(0, int(0.1 * len(s)))], 4),
            "p90": round(s[min(len(s) - 1, int(0.9 * len(s)))], 4),
        }

    return {
        "model": version,
        "operating_point": {"conf": conf, "nms_iou": iou},
        "overall": agg_all,
        "clean": agg_clean,
        "stressed": agg_stressed,
        "by_severity": {k: perception.prf(*v) for k, v in sorted(by_severity.items())},
        "by_source_group": {k: perception.prf(*v) for k, v in sorted(by_group.items())},
        "fp_diagnostics": fp_diag,
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 2) if latencies_ms else None,
            "median": round(statistics.median(latencies_ms), 2) if latencies_ms else None,
            "p95": round(sorted(latencies_ms)[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))], 2) if latencies_ms else None,
        },
        "confidence_distribution": {
            "true_positives": _conf_summary(conf_tp),
            "false_positives": _conf_summary(conf_fp),
        },
        "results": results,
    }


def _ultralytics_clean_map(weights: Path, domain: str, pool_name: str, device: str) -> dict[str, float]:
    """Compute mAP@50 and mAP@50:95 on clean partition images using Ultralytics validator."""
    import yaml
    from ultralytics import YOLO

    tmp = RUNS_DIR / f"_map_{domain}_{pool_name}_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "images" / "val").mkdir(parents=True)
    (tmp / "labels" / "val").mkdir(parents=True)
    for p in pools(domain)[pool_name]:
        shutil.copy2(p, tmp / "images" / "val" / p.name)
        shutil.copy2(label_path(p), tmp / "labels" / "val" / f"{p.stem}.txt")
    cfg = tmp / "data.yaml"
    cfg.write_text(yaml.safe_dump({
        "path": str(tmp),
        "train": "images/val",
        "val": "images/val",
        "names": get_domain(domain).class_names,
    }, sort_keys=False), encoding="utf-8")
    try:
        res = YOLO(str(weights)).val(data=str(cfg), split="val", imgsz=640, batch=8, device=device,
                                      plots=False, verbose=False)
        d = res.results_dict
        return {
            "precision": round(float(d.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(d.get("metrics/recall(B)", 0.0)), 4),
            "mAP50": round(float(d.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(d.get("metrics/mAP50-95(B)", 0.0)), 4),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _strip_results(eval_dict: dict) -> dict:
    return {k: v for k, v in eval_dict.items() if k != "results"}


def _build_frozen_benchmarks(device: str) -> dict[str, list[dict]]:
    specs = {
        "idd": {
            "benchmark_id": "phase2-idd-v1",
            "conditions": ["fog", "rain", "low_light"],
            "band": (0.35, 0.85),
            "size": 48,
            "pool": "heldout",
        },
        "pcb": {
            "benchmark_id": "phase2-pcb-v1",
            "conditions": ["blur", "lighting_variations", "reflections"],
            "band": (0.35, 0.85),
            "size": 60,
            "pool": "heldout",
        },
    }
    manifests = {}
    for dom, sp in specs.items():
        mpath = MANIFESTS_DIR / f"{sp['benchmark_id']}.json"
        if mpath.is_file():
            manifests[dom] = json.loads(mpath.read_text(encoding="utf-8"))["items"]
        else:
            items = evaluation.build_heldout(
                dom, sp["benchmark_id"], sp["conditions"], sp["band"], sp["size"],
                MANIFESTS_DIR / dom, benchmark_id=sp["benchmark_id"], pool_name=sp["pool"],
            )
            shutil.copy2(MANIFESTS_DIR / dom / "heldout_manifest.json", mpath)
            manifests[dom] = items
    return manifests


def _setup_store() -> Store:
    store = Store(PHASE2_ROOT / "phase2.db")
    store.ensure_base_model("idd")
    store.ensure_base_model("pcb")
    return store


# --------------------------------------------------------------------------- Stage: Baselines (Task 4)


def run_baselines(device: str) -> None:
    store = _setup_store()
    benchmarks = _build_frozen_benchmarks(device)

    for dom, job_id in (("idd", "IDD-R0"), ("pcb", "PCB-R0")):
        version = f"{dom}-base"
        model_path = PROJECT_ROOT / store.get_model(version)["path"]

        def _fn(dom=dom, version=version, model_path=model_path):
            items = benchmarks[dom]
            ev = _evaluate_benchmark(store, version, dom, items, device=device)
            clean_map = _ultralytics_clean_map(model_path, dom, "heldout", device=device)
            return {
                "job_id": job_id,
                "domain": dom,
                "model": version,
                "checkpoint_sha256": sha256_file(model_path),
                "device": device,
                "clean_ultralytics_map": clean_map,
                "summary": _strip_results(ev),
                "results": ev["results"],
            }

        _run_job(job_id, {"domain": dom, "model": version, "device": device},
                 METRICS_DIR / f"{job_id}.json", ("job_id", "summary", "clean_ultralytics_map"), _fn)


# --------------------------------------------------------------------------- Stage: Calibration (Task 5)


def run_calibration(device: str) -> None:
    store = _setup_store()
    cal_dir = MANIFESTS_DIR / "idd_calibration"
    cal_manifest = MANIFESTS_DIR / "phase2-idd-cal-v1.json"
    if cal_manifest.is_file():
        items = json.loads(cal_manifest.read_text(encoding="utf-8"))["items"]
    else:
        items = evaluation.build_heldout(
            "idd", "phase2-idd-cal-v1", ["fog", "rain", "low_light"], (0.35, 0.85), 48,
            cal_dir, benchmark_id="phase2-idd-cal-v1", pool_name="calibration",
        )
        shutil.copy2(cal_dir / "heldout_manifest.json", cal_manifest)

    confs = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60)
    ious = (0.30, 0.45, 0.60)

    def _fn():
        sweep = perception.threshold_sweep(
            store, "idd-base", "idd", items,
            conf_thresholds=confs, nms_iou_thresholds=ious,
            device=device, partition="calibration",
        )
        # Also compute precision-maximizing constrained operating point (recall >= fixed_recall - 0.03)
        fixed = sweep["fixed_operating_point"]
        min_rec = (fixed["recall"] or 0.0) - 0.03
        constrained = [p for p in sweep["sweep"] if (p["recall"] or 0.0) >= min_rec and p["precision"] is not None]
        prec_opt = max(constrained, key=lambda p: (p["precision"], p["f1"] or 0.0)) if constrained else sweep["calibrated_operating_point"]
        return {
            "job_id": "IDD-CAL",
            "domain": "idd",
            "model": "idd-base",
            "partition": "calibration",
            "device": device,
            "fixed_operating_point": fixed,
            "best_f1_operating_point": sweep["calibrated_operating_point"],
            "precision_constrained_operating_point": prec_opt,
            "pr_curve": sweep["pr_curve"],
            "sweep": sweep["sweep"],
        }

    _run_job("IDD-CAL", {"domain": "idd", "confs": confs, "ious": ious, "device": device},
             METRICS_DIR / "IDD-CAL.json", ("job_id", "fixed_operating_point", "best_f1_operating_point"), _fn)


# --------------------------------------------------------------------------- Stage: IDD-AW Experiments (Task 6)


def _discover_hard_cases(store: Store, domain: str, version: str, conditions: list[str],
                         device: str, out_dir: Path, max_probes: int = 8) -> dict:
    probe_imgs = [p for p in pools(domain)["probe"] if perception.ground_truth(domain, p)]
    selected_probes = probe_imgs[:max_probes]
    records = []
    ambiguous_filtered = 0
    for idx, src in enumerate(selected_probes):
        truth = perception.ground_truth(domain, src)
        for cond in conditions:
            for sev in (0.45, 0.75):
                seed = perception.derive_seed(f"phase2-{domain}", src.name, cond, sev)
                rec = perception.render_stress(domain, src, cond, sev, seed,
                                              out_dir / "hard_cases" / f"{src.stem}_{cond}_{sev}.png")
                preds = perception.predict(store, version, PROJECT_ROOT / rec["image_path"], device=device)
                sc = perception.score(preds, truth)
                amb_idx = {a["annotation_index"] for a in rec.get("ambiguous_annotations", [])}
                failed_idx = {o["gt_index"] for o in sc["objects"] if o["status"] != "correct"}
                trusted = sorted(failed_idx - amb_idx)
                fp_count = int(sc["fp"])
                if failed_idx and not trusted and fp_count == 0:
                    ambiguous_filtered += 1
                if trusted or fp_count > 0:
                    records.append({
                        "case_id": f"{domain}-hc-{idx:02d}-{cond}-{int(sev*100)}",
                        "origin": "probe",
                        "source_image": rec["source_image"],
                        "condition": cond,
                        "severity": rec["severity"],
                        "seed": seed,
                        "image_path": rec["image_path"],
                        "sha256": rec["sha256"],
                        "trusted_failures": trusted,
                        "fp_count": fp_count,
                        "score": sc,
                    })
    return {
        "n_probes": len(selected_probes),
        "n_generated": len(selected_probes) * len(conditions) * 2,
        "n_verified": len(records),
        "ambiguous_filtered": ambiguous_filtered,
        "cases": records,
    }


def run_idd_experiments(device: str) -> None:
    store = _setup_store()
    benchmarks = _build_frozen_benchmarks(device)
    r0 = json.loads((METRICS_DIR / "IDD-R0.json").read_text(encoding="utf-8"))
    cal = json.loads((METRICS_DIR / "IDD-CAL.json").read_text(encoding="utf-8"))
    cal_op = cal["best_f1_operating_point"]

    hc_bundle = _discover_hard_cases(store, "idd", "idd-base", ["fog", "rain", "low_light"],
                                     device=device, out_dir=RUNS_DIR / "idd_hc", max_probes=8)
    all_cases = hc_bundle["cases"]
    obj_cases = [c for c in all_cases if c["trusted_failures"]]
    fp_cases = [c for c in all_cases if c["fp_count"] > 0]
    cal_val = list(pools("idd")["calibration"][:12])
    train_pool = list(split_images("idd", "train"))
    neg_pool = [p for p in train_pool if not label_classes("idd", p)]
    pos_pool = [p for p in train_pool if label_classes("idd", p)]

    experiments = [
        {"job_id": "IDD-R1", "cases": obj_cases[:24], "replay_ratio": 1.0, "neg_fraction": 0.0,
         "epochs": 10, "batch": 8, "lr0": 0.002, "freeze": 10, "desc": "Corrected training reference"},
        {"job_id": "IDD-R2", "cases": obj_cases[:24], "replay_ratio": 2.0, "neg_fraction": 0.0,
         "epochs": 10, "batch": 8, "lr0": 0.002, "freeze": 10, "desc": "Balanced replay (2:1)"},
        {"job_id": "IDD-R3", "cases": (obj_cases[:18] + [c for c in fp_cases if c not in obj_cases[:18]][:6]),
         "replay_ratio": 2.0, "neg_fraction": 0.15, "epochs": 10, "batch": 8, "lr0": 0.002, "freeze": 10,
         "desc": "FP-aware + negative background replay"},
        {"job_id": "IDD-R4", "cases": (obj_cases[:18] + [c for c in fp_cases if c not in obj_cases[:18]][:6]),
         "replay_ratio": 2.0, "neg_fraction": 0.15, "epochs": 10, "batch": 8, "lr0": 0.0005, "freeze": 12,
         "desc": "Conservative lr0=0.0005, freeze=12"},
    ]

    for exp in experiments:
        jid = exp["job_id"]

        def _fn(exp=exp, jid=jid):
            rdir = RUNS_DIR / jid
            rng = random.Random(42)
            pos_shuf = list(pos_pool)
            neg_shuf = list(neg_pool)
            rng.shuffle(pos_shuf)
            rng.shuffle(neg_shuf)
            n_replay = max(1, int(round(len(exp["cases"]) * exp["replay_ratio"])))
            n_neg = min(len(neg_shuf), int(round(n_replay * exp["neg_fraction"])))
            replay = neg_shuf[:n_neg] + pos_shuf[: n_replay - n_neg]

            ds_info = training.write_dataset("idd", rdir / "dataset", exp["cases"], replay, val_images=cal_val)
            parent_ckpt = PROJECT_ROOT / store.get_model("idd-base")["path"]
            telemetry: dict[str, Any] = {}
            weights = training.finetune(
                parent_ckpt, ds_info["config"], rdir,
                epochs=exp["epochs"], batch=exp["batch"], lr0=exp["lr0"], seed=42,
                on_epoch=lambda _: None, freeze=exp["freeze"], device=device, telemetry_out=telemetry,
            )
            delta = _checkpoint_delta(parent_ckpt, weights)
            ver = f"idd-{jid.lower()}"
            store.register_model(ver, "idd", weights, "idd-base", jid, "candidate")

            fixed_ev = _evaluate_benchmark(store, ver, "idd", benchmarks["idd"], device=device,
                                           conf=perception.CONF_THRESHOLD, iou=perception.NMS_IOU_THRESHOLD)
            cal_ev = _evaluate_benchmark(store, ver, "idd", benchmarks["idd"], device=device,
                                         conf=cal_op["conf"], iou=cal_op["nms_iou"])
            rec_all = evaluation.compare(r0["results"], fixed_ev["results"])
            gate_verdict = evaluation.gate(
                r0["summary"]["stressed"], fixed_ev["stressed"],
                r0["summary"]["clean"], fixed_ev["clean"],
                rec_all, before_items=r0["results"], after_items=fixed_ev["results"],
            )
            clean_map = _ultralytics_clean_map(weights, "idd", "heldout", device=device)
            return {
                "job_id": jid,
                "description": exp["desc"],
                "domain": "idd",
                "model": ver,
                "checkpoint_path": relpath(weights),
                "checkpoint_sha256": sha256_file(weights),
                "dataset": {
                    "hard_cases": ds_info["hard_cases"],
                    "replay": ds_info["replay"],
                    "negative_replay": n_neg,
                    "val_images": ds_info["val_images"],
                },
                "train_telemetry": telemetry,
                "parameter_delta": delta,
                "clean_ultralytics_map": clean_map,
                "fixed_eval": _strip_results(fixed_ev),
                "calibrated_eval": _strip_results(cal_ev),
                "recovery": rec_all["totals"],
                "gate": gate_verdict,
            }

        _run_job(jid, {k: v for k, v in exp.items() if k != "cases"} | {"n_cases": len(exp["cases"]), "device": device},
                 METRICS_DIR / f"{jid}.json", ("job_id", "fixed_eval", "gate", "train_telemetry"), _fn)


# --------------------------------------------------------------------------- Stage: DeepPCB Experiments (Task 7)


def run_pcb_experiments(device: str) -> None:
    store = _setup_store()
    benchmarks = _build_frozen_benchmarks(device)
    r0 = json.loads((METRICS_DIR / "PCB-R0.json").read_text(encoding="utf-8"))

    def _r1():
        bundle = _discover_hard_cases(store, "pcb", "pcb-base", ["blur", "lighting_variations", "reflections"],
                                      device=device, out_dir=RUNS_DIR / "PCB-R1", max_probes=15)
        failure_dist = Counter()
        class_dist = Counter()
        for c in bundle["cases"]:
            for ft in c["score"]["failure_types"]:
                failure_dist[ft] += 1
            for o in c["score"]["objects"]:
                if o["status"] != "correct":
                    class_dist[o["class_name"]] += 1
        return {
            "job_id": "PCB-R1",
            "domain": "pcb",
            "n_probes": bundle["n_probes"],
            "n_generated": bundle["n_generated"],
            "n_verified": bundle["n_verified"],
            "ambiguous_filtered": bundle["ambiguous_filtered"],
            "failure_type_distribution": dict(failure_dist),
            "defect_class_distribution": dict(class_dist),
            "cases": bundle["cases"],
        }

    r1 = _run_job("PCB-R1", {"domain": "pcb", "device": device},
                  METRICS_DIR / "PCB-R1.json", ("job_id", "n_verified", "cases"), _r1)

    def _r2_r3():
        cases = r1["cases"][:30]
        rng = random.Random(42)
        train_pool = list(split_images("pcb", "train"))
        rng.shuffle(train_pool)
        replay = train_pool[: max(1, len(cases))]
        cal_val = list(pools("pcb")["calibration"][:12])
        rdir = RUNS_DIR / "PCB-R2"
        ds_info = training.write_dataset("pcb", rdir / "dataset", cases, replay, val_images=cal_val)
        parent_ckpt = PROJECT_ROOT / store.get_model("pcb-base")["path"]
        telemetry: dict[str, Any] = {}
        weights = training.finetune(
            parent_ckpt, ds_info["config"], rdir,
            epochs=10, batch=8, lr0=0.002, seed=42,
            on_epoch=lambda _: None, freeze=10, device=device, telemetry_out=telemetry,
        )
        delta = _checkpoint_delta(parent_ckpt, weights)
        ver = "pcb-pcb-r2"
        store.register_model(ver, "pcb", weights, "pcb-base", "PCB-R2", "candidate")
        fixed_ev = _evaluate_benchmark(store, ver, "pcb", benchmarks["pcb"], device=device)
        rec_all = evaluation.compare(r0["results"], fixed_ev["results"])
        gate_verdict = evaluation.gate(
            r0["summary"]["stressed"], fixed_ev["stressed"],
            r0["summary"]["clean"], fixed_ev["clean"],
            rec_all, before_items=r0["results"], after_items=fixed_ev["results"],
        )
        clean_map = _ultralytics_clean_map(weights, "pcb", "heldout", device=device)
        return {
            "job_id": "PCB-R2-R3",
            "domain": "pcb",
            "model": ver,
            "checkpoint_path": relpath(weights),
            "checkpoint_sha256": sha256_file(weights),
            "dataset": {"hard_cases": ds_info["hard_cases"], "replay": ds_info["replay"], "val_images": ds_info["val_images"]},
            "train_telemetry": telemetry,
            "parameter_delta": delta,
            "clean_ultralytics_map": clean_map,
            "fixed_eval": _strip_results(fixed_ev),
            "recovery": rec_all["totals"],
            "gate": gate_verdict,
        }

    _run_job("PCB-R2-R3", {"domain": "pcb", "epochs": 10, "batch": 8, "lr0": 0.002, "freeze": 10, "device": device},
             METRICS_DIR / "PCB-R2-R3.json", ("job_id", "fixed_eval", "gate"), _r2_r3)


# --------------------------------------------------------------------------- Stage: Dashboard E2E (Task 8)


def run_dashboard_e2e(device: str) -> None:
    def _fn():
        store = Store()
        store.ensure_base_model("idd")
        store.ensure_base_model("pcb")
        runs_out = {}
        for dom in ("idd", "pcb"):
            probe_imgs = [p for p in pools(dom)["probe"] if perception.ground_truth(dom, p)]
            image = relpath(probe_imgs[0])
            run_id = runner.create_run(store, dom, image, {
                "related_images": 6, "variant_seeds": 1, "heldout_size": 8,
                "epochs": 2, "batch": 8, "device": device,
            })
            with compiled(store) as graph:
                state = {"run_id": run_id, "domain": dom, "image": image,
                         "config": store.get_run(run_id)["config"],
                         "parent_model": store.current_model(dom)["version"]}
                res1 = graph.invoke(state, runner.thread(run_id))
                assert "__interrupt__" in res1
                graph.invoke(Command(resume={"approved": True, "reviewer": "phase2-validator", "rejected_case_ids": []}),
                             runner.thread(run_id))
            r = store.get_run(run_id)
            cand = store.get_model(r["candidate_model"]) if r.get("candidate_model") else None
            cur = store.current_model(dom)
            if r["summary"].get("gate", {}).get("status") != "PASS" and cand:
                assert cur["version"] != cand["version"], "Rejected candidate must not replace parent!"
            runs_out[dom] = {
                "run_id": run_id,
                "status": r["status"],
                "gate_status": r["summary"].get("gate", {}).get("status"),
                "parent_model": r["parent_model"],
                "candidate_model": r["candidate_model"],
                "current_model_after": cur["version"],
                "n_verified": r["summary"].get("n_verified"),
            }
        return {"job_id": "DASHBOARD-E2E", "runs": runs_out}

    _run_job("DASHBOARD-E2E", {"device": device},
             METRICS_DIR / "DASHBOARD-E2E.json", ("job_id", "runs"), _fn)


# --------------------------------------------------------------------------- Stage: Final Test (Task 10)


def _group_bootstrap_ci(before_results: list[dict], after_results: list[dict],
                        domain: str, n_boot: int = 500, seed: int = 42) -> dict:
    by_grp_b: dict[str, list[dict]] = defaultdict(list)
    by_grp_a: dict[str, list[dict]] = defaultdict(list)
    for rb, ra in zip(before_results, after_results):
        grp = rb["item"].get("source_group") or source_group(domain, PROJECT_ROOT / rb["item"]["source_image"])
        by_grp_b[grp].append(rb)
        by_grp_a[grp].append(ra)
    groups = sorted(by_grp_b.keys())
    if len(groups) < 2:
        return {"groups": len(groups), "note": "insufficient independent groups for bootstrap"}
    rng = random.Random(seed)
    f1_diffs, rec_diffs, prec_diffs = [], [], []
    for _ in range(n_boot):
        sample = [rng.choice(groups) for _ in groups]
        b_s = [r for g in sample for r in by_grp_b[g]]
        a_s = [r for g in sample for r in by_grp_a[g]]
        ab = perception.aggregate(b_s)
        aa = perception.aggregate(a_s)
        if ab["f1"] is not None and aa["f1"] is not None:
            f1_diffs.append(aa["f1"] - ab["f1"])
        if ab["recall"] is not None and aa["recall"] is not None:
            rec_diffs.append(aa["recall"] - ab["recall"])
        if ab["precision"] is not None and aa["precision"] is not None:
            prec_diffs.append(aa["precision"] - ab["precision"])

    def ci(vals: list[float]) -> dict:
        s = sorted(vals)
        return {"mean": round(statistics.mean(s), 4),
                "ci95_low": round(s[int(0.025 * len(s))], 4),
                "ci95_high": round(s[int(0.975 * len(s))], 4)}

    return {"groups": len(groups), "n_boot": n_boot, "f1_diff": ci(f1_diffs),
            "recall_diff": ci(rec_diffs), "precision_diff": ci(prec_diffs)}


def run_final_test(device: str) -> None:
    store = _setup_store()

    def _select_best(domain: str, job_ids: list[str]) -> tuple[str, str]:
        best_ver = f"{domain}-base"
        best_f1 = -1.0
        for jid in job_ids:
            p = METRICS_DIR / f"{jid}.json"
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            ckpt = PROJECT_ROOT / d["checkpoint_path"]
            store.register_model(d["model"], domain, ckpt, f"{domain}-base", jid, "candidate")
            f1 = d["fixed_eval"]["stressed"].get("f1") or 0.0
            if d["gate"]["status"] == "PASS" and f1 > best_f1:
                best_f1 = f1
                best_ver = d["model"]
        if best_ver == f"{domain}-base":
            # Also report highest stressed F1 candidate for diagnostic comparison
            for jid in job_ids:
                p = METRICS_DIR / f"{jid}.json"
                if not p.is_file():
                    continue
                d = json.loads(p.read_text(encoding="utf-8"))
                f1 = d["fixed_eval"]["stressed"].get("f1") or 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_ver = d["model"]
        return best_ver, ("promoted" if best_ver != f"{domain}-base" else "base_retained")

    idd_cand, _ = _select_best("idd", ["IDD-R1", "IDD-R2", "IDD-R3", "IDD-R4"])
    pcb_cand, _ = _select_best("pcb", ["PCB-R2-R3"])
    cal = json.loads((METRICS_DIR / "IDD-CAL.json").read_text(encoding="utf-8"))
    cal_op = cal["best_f1_operating_point"]

    specs = {
        "idd": ("phase2-idd-final-v1", ["fog", "rain", "low_light"], idd_cand, 48),
        "pcb": ("phase2-pcb-final-v1", ["blur", "lighting_variations", "reflections"], pcb_cand, 45),
    }

    def _fn():
        out = {}
        for dom, (bid, conds, cand_ver, size) in specs.items():
            items = evaluation.build_heldout(
                dom, bid, conds, (0.35, 0.85), size, MANIFESTS_DIR / f"{dom}_final",
                benchmark_id=bid, pool_name="final_test",
            )
            base_ev = _evaluate_benchmark(store, f"{dom}-base", dom, items, device=device)
            cand_ev = _evaluate_benchmark(store, cand_ver, dom, items, device=device)
            entry = {
                "base_model": f"{dom}-base",
                "candidate_model": cand_ver,
                "base_fixed": _strip_results(base_ev),
                "candidate_fixed": _strip_results(cand_ev),
                "bootstrap_ci_fixed": _group_bootstrap_ci(base_ev["results"], cand_ev["results"], dom),
            }
            if dom == "idd":
                base_cal = _evaluate_benchmark(store, f"{dom}-base", dom, items, device=device,
                                               conf=cal_op["conf"], iou=cal_op["nms_iou"])
                cand_cal = _evaluate_benchmark(store, cand_ver, dom, items, device=device,
                                               conf=cal_op["conf"], iou=cal_op["nms_iou"])
                entry["calibrated_operating_point"] = {"conf": cal_op["conf"], "nms_iou": cal_op["nms_iou"]}
                entry["base_calibrated"] = _strip_results(base_cal)
                entry["candidate_calibrated"] = _strip_results(cand_cal)
            out[dom] = entry
        return {"job_id": "FINAL-TEST", "results": out}

    _run_job("FINAL-TEST", {"device": device, "idd_cand": idd_cand, "pcb_cand": pcb_cand},
             METRICS_DIR / "FINAL-TEST.json", ("job_id", "results"), _fn)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 durable experiments")
    parser.add_argument("stage", choices=["baselines", "calibration", "idd", "pcb", "dashboard", "final", "all"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)["device"]
    print(f"Phase 2 Runner starting stage={args.stage} device={device} (hw={detect_hardware()['arch']})")
    _acquire_lock()
    try:
        if args.stage in ("baselines", "all"):
            run_baselines(device)
        if args.stage in ("calibration", "all"):
            run_calibration(device)
        if args.stage in ("idd", "all"):
            run_idd_experiments(device)
        if args.stage in ("pcb", "all"):
            run_pcb_experiments(device)
        if args.stage in ("dashboard", "all"):
            run_dashboard_e2e(device)
        if args.stage in ("final", "all"):
            run_final_test(device)
    finally:
        _release_lock()


if __name__ == "__main__":
    main()
