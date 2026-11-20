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
from src.closed_loop.store import Store, sha256_file
from src.generation.procedural import ProceduralScenarioGenerator
from src.perception.detector import YOLODetector
from src.perception.matching import match_detections

CONF_THRESHOLD = 0.25
OBJECT_FAILURES = ("missed_detection", "wrong_class", "localization_error")

_generator = ProceduralScenarioGenerator()
_detectors: dict[tuple[str, str, float], YOLODetector] = {}
_lock = threading.Lock()


# --------------------------------------------------------------------------- detectors


def detector(store: Store, version: str, conf: float = CONF_THRESHOLD) -> YOLODetector:
    model = store.get_model(version)
    if model is None:
        raise ValueError(f"Unknown model version {version!r}")
    key = (version, model["sha256"], conf)
    with _lock:
        if key not in _detectors:
            path = PROJECT_ROOT / model["path"]
            if sha256_file(path) != model["sha256"]:
                raise ValueError(f"Checkpoint {model['path']} does not match its registered SHA-256")
            _detectors[key] = YOLODetector(str(path), conf_threshold=conf, iou_threshold=0.45, device="cpu")
        return _detectors[key]


def predict(store: Store, version: str, image: Path, conf: float = CONF_THRESHOLD) -> list[dict]:
    det = detector(store, version, conf)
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
    return {"objects": [{"gt_index": i, "class_id": t["class_id"], "class_name": t["class_name"], "status": s}
                        for i, (t, s) in enumerate(zip(truth, status))],
            "tp": tp, "fn": len(truth) - tp, "fp": fp,
            "failure_types": sorted({s for s in status if s != "correct"} |
                                    ({"false_positive"} if any(f["error_type"] == "false_positive"
                                                               for f in match["failures"]) else set()))}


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
