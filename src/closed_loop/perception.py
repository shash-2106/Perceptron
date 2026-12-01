"""Detector inference, deterministic stress rendering and per-object scoring.

Reuses the project's existing components:
  * ``src.generation.procedural.ProceduralScenarioGenerator`` (driving / PCB corruptions,
    pixel-aligned so YOLO boxes stay valid, plus its visual-ambiguity check),
  * ``src.perception.detector.YOLODetector`` (Ultralytics wrapper),
  * ``src.perception.matching.match_detections`` (one-to-one matching, failure types).

A ground-truth object is *correctly predicted* when a prediction with confidence >= the
detector threshold matches it at IoU >= 0.5 with the correct class.
"""
from __future__ import annotations

import hashlib
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.closed_loop.domains import PROJECT_ROOT, get_domain, label_path, read_labels, relpath
from src.closed_loop.hardware import resolve_device
from src.closed_loop.store import Store, sha256_file
from src.generation.procedural import ProceduralScenarioGenerator
from src.perception.detector import YOLODetector
from src.perception.matching import intersection_over_union, match_detections

CONF_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.45
OBJECT_FAILURES = ("missed_detection", "wrong_class", "localization_error")

_generator = ProceduralScenarioGenerator()
_detectors: dict[tuple[str, str, float, float, str], YOLODetector] = {}
_lock = threading.Lock()


# --------------------------------------------------------------------------- detectors


def detector(store: Store, version: str, conf: float = CONF_THRESHOLD, iou: float = NMS_IOU_THRESHOLD,
             device: str | None = None) -> YOLODetector:
    model = store.get_model(version)
    if model is None:
        raise ValueError(f"Unknown model version {version!r}")
    resolved_dev = resolve_device(device)["device"]
    key = (version, model["sha256"], float(conf), float(iou), resolved_dev)
    with _lock:
        if key not in _detectors:
            path = PROJECT_ROOT / model["path"]
            if sha256_file(path) != model["sha256"]:
                raise ValueError(f"Checkpoint {model['path']} does not match its registered SHA-256")
            _detectors[key] = YOLODetector(str(path), conf_threshold=conf, iou_threshold=iou, device=resolved_dev)
        return _detectors[key]


def predict(store: Store, version: str, image: Path, conf: float = CONF_THRESHOLD,
            iou: float = NMS_IOU_THRESHOLD, device: str | None = None) -> list[dict]:
    det = detector(store, version, conf=conf, iou=iou, device=device)
    with _lock:  # Ultralytics models are not thread-safe
        return det.predict(str(image))


# --------------------------------------------------------------------------- stress rendering


def derive_seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def render_stress(domain: str, source: Path, condition: str, severity: float, seed: int, out_path: Path) -> dict:
    """Apply one observation condition with the existing procedural generator; returns provenance."""
    dom = get_domain(domain)
    dom.condition(condition)  # validates
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image {source}")
    sev = max(0.1, min(1.0, float(severity)))
    rng = np.random.default_rng(seed)
    name = condition.replace("_", " ") if dom.generator_domain == "driving" else condition
    if dom.generator_domain == "driving":
        stressed, params = _generator._apply_driving_condition(image, name, sev, rng)
    else:
        stressed, params = _generator._apply_pcb_condition(image, name, sev, rng)
    if stressed.shape != image.shape:
        raise ValueError("Stress transform changed the image geometry; labels would be invalid")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), stressed)
    ambiguous, flagged = _generator._assess_visual_ambiguity(label_path(source), name, sev)
    return {"source_image": relpath(source), "image_path": relpath(out_path), "condition": condition,
            "severity": sev, "seed": int(seed), "sha256": sha256_file(out_path),  # exact: needed to re-render
            "params": {k: v for k, v in params.items() if isinstance(v, (int, float, str))},
            "ambiguous_annotations": ambiguous, "label_ambiguity_flag": bool(flagged)}


def verify_render(domain: str, record: dict, scratch: Path) -> bool:
    """Re-render from provenance and compare SHA-256 (determinism / sample integrity)."""
    again = render_stress(domain, PROJECT_ROOT / record["source_image"], record["condition"], record["severity"],
                          record["seed"], scratch)
    try:
        return again["sha256"] == record["sha256"]
    finally:
        scratch.unlink(missing_ok=True)


# --------------------------------------------------------------------------- scoring


def ground_truth(domain: str, source: Path) -> list[dict]:
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    return read_labels(domain, source, (image.shape[1], image.shape[0]))


def classify_false_positives(predictions: list[dict], truth: list[dict], *, iou_threshold: float = 0.50,
                             localization_iou_threshold: float = 0.10,
                             duplicate_iou_threshold: float = 0.50) -> list[dict]:
    """Classify every non-TP prediction into class_confusion, localization_error, duplicate_detection, or background_hallucination."""
    if not predictions:
        return []
    match = match_detections(
        predictions,
        truth,
        iou_threshold=iou_threshold,
        localization_iou_threshold=localization_iou_threshold,
        duplicate_iou_threshold=duplicate_iou_threshold,
    )
    type_map = {
        "wrong_class": "class_confusion",
        "localization_error": "localization_error",
        "duplicate_detection": "duplicate_detection",
        "false_positive": "background_hallucination",
    }
    fp_by_idx: dict[int, dict] = {}
    for f in match["failures"]:
        fp_type = type_map.get(f["error_type"])
        if not fp_type:
            continue
        for pi in f.get("prediction_indices", []):
            p = predictions[pi]
            fp_by_idx[pi] = {
                "pred_index": pi,
                "class_id": int(p["class_id"]),
                "class_name": str(p.get("class_name", p["class_id"])),
                "confidence": float(p.get("confidence", 0.0)),
                "fp_type": fp_type,
                "iou": f.get("iou"),
            }
    return [fp_by_idx[k] for k in sorted(fp_by_idx)]


def score(predictions: list[dict], truth: list[dict]) -> dict:
    """Per-object outcome against ground truth using the project matcher."""
    match = match_detections(predictions, truth) if truth or predictions else {"matches": [], "failures": []}
    status = ["missed_detection"] * len(truth)
    for m in match["matches"]:
        status[m["ground_truth_index"]] = "correct" if m["correct_class"] else "wrong_class"
    for f in match["failures"]:
        if f["error_type"] == "localization_error":
            status[f["ground_truth_indices"][0]] = "localization_error"
    tp = status.count("correct")
    fp = len(predictions) - tp
    fp_details = classify_false_positives(predictions, truth)
    fp_failure_types = set()
    if any(f["error_type"] == "false_positive" for f in match["failures"]):
        fp_failure_types.add("false_positive")
    if any(f["error_type"] == "duplicate_detection" for f in match["failures"]):
        fp_failure_types.add("duplicate_detection")
    return {"objects": [{"gt_index": i, "class_id": t["class_id"], "class_name": t["class_name"], "status": s}
                        for i, (t, s) in enumerate(zip(truth, status))],
            "tp": tp, "fn": len(truth) - tp, "fp": fp,
            "fp_details": fp_details,
            "failure_types": sorted({s for s in status if s != "correct"} | fp_failure_types)}


def _sev_band(severity: float) -> str:
    if severity < 0.4:
        return "low"
    if severity < 0.7:
        return "medium"
    return "high"


def _conf_band(conf: float) -> str:
    if conf < 0.35:
        return "<0.35"
    if conf < 0.50:
        return "0.35-0.50"
    if conf < 0.75:
        return "0.50-0.75"
    return ">=0.75"


def aggregate_fp_diagnostics(results: list[dict]) -> dict:
    """Report false positives by type, condition, severity band, predicted class, and confidence."""
    by_type: dict[str, int] = defaultdict(int)
    by_condition: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_severity: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_class: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_conf: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total_fp = 0
    for r in results:
        cond = r["item"].get("condition") or "clean"
        sev = _sev_band(float(r["item"].get("severity") or 0.0))
        for fp in r["score"].get("fp_details", []):
            total_fp += 1
            ftype = fp["fp_type"]
            cname = fp["class_name"]
            cband = _conf_band(float(fp["confidence"]))
            by_type[ftype] += 1
            by_condition[cond]["total"] += 1
            by_condition[cond][ftype] += 1
            by_severity[sev]["total"] += 1
            by_severity[sev][ftype] += 1
            by_class[cname]["total"] += 1
            by_class[cname][ftype] += 1
            by_conf[cband]["total"] += 1
            by_conf[cband][ftype] += 1
    return {
        "total_fp": total_fp,
        "by_type": dict(sorted(by_type.items())),
        "by_condition": {k: dict(sorted(v.items())) for k, v in sorted(by_condition.items())},
        "by_severity": {k: dict(sorted(v.items())) for k, v in sorted(by_severity.items())},
        "by_predicted_class": {k: dict(sorted(v.items())) for k, v in sorted(by_class.items())},
        "by_confidence": {k: dict(sorted(v.items())) for k, v in sorted(by_conf.items())},
    }


def threshold_sweep(store: Store, version: str, domain: str, items: list[dict],
                    conf_thresholds: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65),
                    nms_iou_thresholds: tuple[float, ...] = (0.35, 0.45, 0.55),
                    device: str | None = None, *, partition: str = "calibration") -> dict:
    """Diagnostic sweep over confidence and NMS IoU thresholds on a calibration partition."""
    if partition == "final_test":
        raise ValueError("Calibration threshold sweeps must never run on the final_test partition")
    confs = sorted({round(float(c), 4) for c in conf_thresholds})
    ious = sorted({round(float(i), 4) for i in nms_iou_thresholds})
    min_conf = min(confs)
    truth_cache = {
        item["source_image"]: ground_truth(domain, PROJECT_ROOT / item["source_image"])
        for item in items
    }

    sweep_points = []
    for nms_iou in ious:
        raw_preds = {
            item["item_id"]: predict(store, version, PROJECT_ROOT / item["image_path"],
                                     conf=min_conf, iou=nms_iou, device=device)
            for item in items
        }
        for conf in confs:
            results = []
            for item in items:
                preds = [p for p in raw_preds[item["item_id"]] if float(p.get("confidence", 0.0)) >= conf]
                sc = score(preds, truth_cache[item["source_image"]])
                results.append({"item": item, "score": sc})
            agg = aggregate(results)
            fp_diag = aggregate_fp_diagnostics(results)
            sweep_points.append({
                "conf": conf,
                "nms_iou": nms_iou,
                "tp": agg["tp"],
                "fp": agg["fp"],
                "fn": agg["fn"],
                "precision": agg["precision"],
                "recall": agg["recall"],
                "f1": agg["f1"],
                "fp_by_type": fp_diag["by_type"],
            })

    fixed_point = next(
        (p for p in sweep_points if abs(p["conf"] - CONF_THRESHOLD) < 1e-6 and abs(p["nms_iou"] - NMS_IOU_THRESHOLD) < 1e-6),
        None,
    )
    valid_points = [p for p in sweep_points if p["f1"] is not None]
    best_point = max(valid_points, key=lambda p: (p["f1"], p["precision"] or 0.0)) if valid_points else None
    pr_curve = sorted(
        [{"conf": p["conf"], "nms_iou": p["nms_iou"], "precision": p["precision"], "recall": p["recall"], "f1": p["f1"]}
         for p in sweep_points if p["precision"] is not None and p["recall"] is not None],
        key=lambda p: (p["recall"], -(p["precision"] or 0.0)),
    )
    return {
        "partition": partition,
        "model": version,
        "images": len(items),
        "fixed_operating_point": fixed_point,
        "calibrated_operating_point": best_point,
        "pr_curve": pr_curve,
        "sweep": sweep_points,
    }


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def aggregate(results: list[dict]) -> dict:
    """results: [{"item": {...condition...}, "score": score(...)}] -> totals and breakdowns."""
    tp = sum(r["score"]["tp"] for r in results)
    fp = sum(r["score"]["fp"] for r in results)
    fn = sum(r["score"]["fn"] for r in results)
    by_class: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_condition: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in results:
        cond = r["item"].get("condition") or "clean"
        by_condition[cond][0] += r["score"]["tp"]
        by_condition[cond][1] += r["score"]["fp"]
        by_condition[cond][2] += r["score"]["fn"]
        for o in r["score"]["objects"]:
            by_class[o["class_name"]][0] += o["status"] == "correct"
            by_class[o["class_name"]][1] += 1
    return {"images": len(results), "objects": tp + fn, **prf(tp, fp, fn),
            "by_class": {k: {"correct": v[0], "objects": v[1], "recall": v[0] / v[1] if v[1] else None}
                         for k, v in sorted(by_class.items())},
            "by_condition": {k: prf(*v) for k, v in sorted(by_condition.items())}}
