#!/usr/bin/env python3
"""
Comprehensive Validation-Set Stress Evaluation and Perception Failure Benchmark.
Evaluates trained YOLO checkpoints on paired clean vs. procedurally perturbed scenarios
across Domain 1 (PCB Defect Inspection) and Domain 2 (IDD-AW Autonomous Driving).

Computes:
- Precision, Recall, mAP@50, mAP@50-95 (official COCO metrics)
- Class-level degradation breakdown
- False Positives (FP) and False Negatives (FN) counts
- Visual ambiguity flagging for small/saturated objects
- Side-by-side failure case visualizations (Original vs Transformed)
- Structured JSON and CSV export
"""

import os
import sys
import argparse
import json
import csv
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

# Ensure workspace root is in python path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.detector import get_checkpoint_path
from src.generation.procedural import ProceduralScenarioGenerator


DOMAIN_DEFAULTS = {
    "driving": {
        "config": "configs/domain2_idd.yaml",
        "val_images": "data/processed/idd_aw/images/val",
        "val_labels": "data/processed/idd_aw/labels/val",
        "conditions": ["fog", "rain", "glare", "low light", "occlusion"],
        "class_names": {
            0: "car", 1: "motorcycle", 2: "rider", 3: "person",
            4: "bus", 5: "truck", 6: "auto_rickshaw"
        }
    },
    "pcb": {
        "config": "configs/domain1_pcb.yaml",
        "val_images": "data/processed/pcb/images/val",
        "val_labels": "data/processed/pcb/labels/val",
        "conditions": ["lighting variations", "reflections", "blur", "occlusion"],
        "class_names": {
            0: "Open", 1: "Short", 2: "Mousebite", 3: "Spur",
            4: "Missing-hole", 5: "Copper"
        }
    }
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run Perception Failure Stress Benchmark")
    parser.add_argument("--domain", type=str, required=True, choices=["driving", "pcb"], help="Domain to benchmark")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path (defaults to verified trained checkpoint)")
    parser.add_argument("--conditions", type=str, nargs="+", default=None, help="Conditions to evaluate (defaults to domain standard)")
    parser.add_argument("--severities", type=float, nargs="+", default=[0.3, 0.7], help="Severity levels in [0.1, 1.0]")
    parser.add_argument("--sample-limit", type=int, default=None, help="Limit number of validation images (for initial sanity run)")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for inference")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, mps)")
    parser.add_argument("--output-dir", type=str, default="outputs/stress_benchmark", help="Output directory for reports & artifacts")
    parser.add_argument("--save-visuals", action="store_true", default=True, help="Save failure case side-by-side visualizations")
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Metric & Detection Helpers
# -----------------------------------------------------------------------------

def parse_yolo_labels(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    """Parse YOLO format annotations: [(class_id, x_center, y_center, width, height)]."""
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:5])
            boxes.append((cls_id, xc, yc, w, h))
    return boxes


def box_iou_xywh(box1, box2) -> float:
    """Compute IoU between two normalized [xc, yc, w, h] boxes."""
    b1_x1, b1_x2 = box1[0] - box1[2] / 2, box1[0] + box1[2] / 2
    b1_y1, b1_y2 = box1[1] - box1[3] / 2, box1[1] + box1[3] / 2

    b2_x1, b2_x2 = box2[0] - box2[2] / 2, box2[0] + box2[2] / 2
    b2_y1, b2_y2 = box2[1] - box2[3] / 2, box2[1] + box2[3] / 2

    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = (box1[2] * box1[3]) + (box2[2] * box2[3]) - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def compute_image_matches(gt_boxes, pred_boxes, iou_thresh: float = 0.5):
    """
    Match predictions to ground truth.
    Returns: tp_count, fp_count, fn_count, matched_gt_indices
    """
    matched_gt = set()
    tp = 0
    fp = 0

    # Sort predictions by confidence descending
    sorted_preds = sorted(pred_boxes, key=lambda x: x["conf"], reverse=True)

    for p in sorted_preds:
        p_cls = p["cls"]
        p_box = p["box_xywh"]
        best_iou = 0.0
        best_gt_idx = -1

        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            gt_cls = gt[0]
            gt_box = gt[1:5]
            if p_cls == gt_cls:
                iou = box_iou_xywh(p_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx

        if best_iou >= iou_thresh and best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn, matched_gt


def draw_visual_comparison(
    orig_img_path: Path,
    trans_img_path: Path,
    gt_boxes: List[Tuple[int, float, float, float, float]],
    orig_preds: List[Dict[str, Any]],
    trans_preds: List[Dict[str, Any]],
    class_names: Dict[int, str],
    out_save_path: Path,
    condition: str,
    severity: float
):
    """Render side-by-side visualization of original vs transformed image with detections."""
    img1 = cv2.imread(str(orig_img_path))
    img2 = cv2.imread(str(trans_img_path))
    if img1 is None or img2 is None:
        return

    # Resize to identical standard height for visualization
    target_h = 720
    w1 = int(img1.shape[1] * (target_h / img1.shape[0]))
    img1 = cv2.resize(img1, (w1, target_h))
    w2 = int(img2.shape[1] * (target_h / img2.shape[0]))
    img2 = cv2.resize(img2, (w2, target_h))

    # Draw Ground Truth on Left (Green dashed/thin)
    for gt in gt_boxes:
        cls_id, xc, yc, bw, bh = gt
        x1 = int((xc - bw / 2) * w1)
        y1 = int((yc - bh / 2) * target_h)
        x2 = int((xc + bw / 2) * w1)
        y2 = int((yc + bh / 2) * target_h)
        cv2.rectangle(img1, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img1, f"GT:{class_names.get(cls_id, str(cls_id))}", (x1, max(y1 - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Draw Predictions on Left (Cyan)
    for p in orig_preds:
        xc, yc, bw, bh = p["box_xywh"]
        x1 = int((xc - bw / 2) * w1)
        y1 = int((yc - bh / 2) * target_h)
        x2 = int((xc + bw / 2) * w1)
        y2 = int((yc + bh / 2) * target_h)
        cv2.rectangle(img1, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(img1, f"{p['name']} {p['conf']:.2f}", (x1, min(y2 + 15, target_h - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # Draw Ground Truth on Right (Green)
    for gt in gt_boxes:
        cls_id, xc, yc, bw, bh = gt
        x1 = int((xc - bw / 2) * w2)
        y1 = int((yc - bh / 2) * target_h)
        x2 = int((xc + bw / 2) * w2)
        y2 = int((yc + bh / 2) * target_h)
        cv2.rectangle(img2, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Draw Predictions on Right (Magenta for degraded/perturbed)
    for p in trans_preds:
        xc, yc, bw, bh = p["box_xywh"]
        x1 = int((xc - bw / 2) * w2)
        y1 = int((yc - bh / 2) * target_h)
        x2 = int((xc + bw / 2) * w2)
        y2 = int((yc + bh / 2) * target_h)
        cv2.rectangle(img2, (x1, y1), (x2, y2), (0, 140, 255), 2)
        cv2.putText(img2, f"{p['name']} {p['conf']:.2f}", (x1, min(y2 + 15, target_h - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)

    # Add Titles
    cv2.putText(img1, f"BASELINE (Clean)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(img2, f"STRESSED: {condition.upper()} (sev={severity})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 140, 255), 2)

    side_by_side = np.hstack([img1, img2])
    out_save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_save_path), side_by_side)


# -----------------------------------------------------------------------------
# Main Benchmark Pipeline
# -----------------------------------------------------------------------------

def run_stress_benchmark():
    args = parse_args()
    domain = args.domain.lower()
    defaults = DOMAIN_DEFAULTS[domain]

    # Priority 1: Checkpoint resolution with strict failure on missing checkpoint
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Specified checkpoint not found: {ckpt_path}")
    else:
        ckpt_path = get_checkpoint_path(domain)

    print("=" * 70)
    print(" Perceptron Validation-Set Perception Stress Benchmark")
    print("=" * 70)
    print(f"Domain:              {domain.upper()}")
    print(f"Checkpoint:          {ckpt_path} (Explicitly verified)")
    print(f"Severities:          {args.severities}")
    print(f"Sample Limit:        {args.sample_limit or 'Full Validation Split'}")
    print(f"Output Directory:    {args.output_dir}")
    print("=" * 70)

    # Load model
    model = YOLO(str(ckpt_path))
    class_names = defaults["class_names"]

    # Gather validation images and paired labels
    val_img_dir = Path(defaults["val_images"])
    val_label_dir = Path(defaults["val_labels"])
    all_img_files = sorted(list(val_img_dir.glob("*.jpg")) + list(val_img_dir.glob("*.png")))
    if not all_img_files:
        raise FileNotFoundError(f"No validation images found in {val_img_dir}")

    if args.sample_limit:
        img_files = all_img_files[:args.sample_limit]
    else:
        img_files = all_img_files

    print(f"[*] Processing {len(img_files)} paired validation images...")

    conditions = args.conditions or defaults["conditions"]
    out_root = Path(args.output_dir) / domain
    out_root.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Step 1: Baseline Evaluation on Clean Split
    # -------------------------------------------------------------------------
    print("\n" + "-" * 50)
    print(" [1/3] Running Baseline Evaluation on Clean Images")
    print("-" * 50)

    # Create temporary baseline dataset YAML
    base_eval_dir = out_root / "baseline"
    base_img_dir = base_eval_dir / "images" / "val"
    base_lbl_dir = base_eval_dir / "labels" / "val"
    base_img_dir.mkdir(parents=True, exist_ok=True)
    base_lbl_dir.mkdir(parents=True, exist_ok=True)

    clean_records = {}
    for p in img_files:
        dest_img = base_img_dir / p.name
        if not dest_img.exists():
            shutil.copy2(p, dest_img)

        # Copy matching label
        src_lbl = val_label_dir / f"{p.stem}.txt"
        dest_lbl = base_lbl_dir / f"{p.stem}.txt"
        if src_lbl.exists() and not dest_lbl.exists():
            shutil.copy2(src_lbl, dest_lbl)

        # Cache baseline image predictions for paired comparison
        res = model.predict(str(p), conf=0.25, verbose=False)[0]
        preds = []
        for box in res.boxes:
            c = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()
            orig_h, orig_w = res.orig_shape
            xmin, ymin, xmax, ymax = xyxy
            w = (xmax - xmin) / orig_w
            h = (ymax - ymin) / orig_h
            cx = (xmin + xmax) / (2.0 * orig_w)
            cy = (ymin + ymax) / (2.0 * orig_h)
            preds.append({
                "cls": c,
                "name": class_names.get(c, str(c)),
                "conf": conf,
                "box_xywh": [cx, cy, w, h],
                "box_xyxy": xyxy
            })

        gt_boxes = parse_yolo_labels(src_lbl)
        tp, fp, fn, _ = compute_image_matches(gt_boxes, preds)
        clean_records[p.stem] = {
            "source_path": str(p),
            "gt_count": len(gt_boxes),
            "preds": preds,
            "tp": tp,
            "fp": fp,
            "fn": fn
        }

    # Evaluate baseline split with YOLO val
    base_yaml_path = base_eval_dir / "dataset.yaml"
    base_yaml_data = {
        "path": str(base_eval_dir.resolve()),
        "train": "images/val",
        "val": "images/val",
        "names": class_names
    }
    base_yaml_path.write_text(yaml.dump(base_yaml_data))

    val_metrics = model.val(
        data=str(base_yaml_path),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        verbose=False
    )

    baseline_metrics = {
        "precision": float(val_metrics.box.mp),
        "recall": float(val_metrics.box.mr),
        "mAP50": float(val_metrics.box.map50),
        "mAP50_95": float(val_metrics.box.map),
        "total_images": len(img_files),
        "per_class": {}
    }
    for idx, cname in class_names.items():
        if idx < len(val_metrics.box.maps):
            # Extract class-level metrics safely
            try:
                p_c, r_c, ap50_c, ap_c = val_metrics.box.class_result(idx)
                baseline_metrics["per_class"][cname] = {
                    "precision": float(p_c),
                    "recall": float(r_c),
                    "mAP50": float(ap50_c),
                    "mAP50_95": float(ap_c)
                }
            except Exception:
                pass

    print(f"[✓] Baseline Metrics: mAP@50={baseline_metrics['mAP50']:.4f} | Recall={baseline_metrics['recall']:.4f} | Precision={baseline_metrics['precision']:.4f}")

    # -------------------------------------------------------------------------
    # Step 2: Controlled Scenario Generation & Stress Evaluation
    # -------------------------------------------------------------------------
    print("\n" + "-" * 50)
    print(" [2/3] Executing Controlled Stress Evaluations")
    print("-" * 50)

    generator = ProceduralScenarioGenerator()
    benchmark_results = {
        "domain": domain,
        "checkpoint": str(ckpt_path),
        "baseline": baseline_metrics,
        "conditions_evaluated": conditions,
        "severities_evaluated": args.severities,
        "scenarios": {},
        "failure_analysis": {}
    }

    summary_rows = [
        {
            "Condition": "Baseline (Clean)",
            "Severity": 0.0,
            "Precision": baseline_metrics["precision"],
            "Recall": baseline_metrics["recall"],
            "mAP50": baseline_metrics["mAP50"],
            "mAP50_95": baseline_metrics["mAP50_95"],
            "Delta_mAP50": 0.0,
            "Delta_Recall": 0.0,
            "Total_FP": sum(r["fp"] for r in clean_records.values()),
            "Total_FN": sum(r["fn"] for r in clean_records.values())
        }
    ]

    failure_cases_pool = []

    for cond in conditions:
        cond_tag = cond.lower().replace(" ", "_")
        benchmark_results["scenarios"][cond] = {}

        for sev in args.severities:
            slice_key = f"sev_{sev:.1f}"
            print(f"\n[*] Evaluating condition '{cond}' at severity {sev:.1f}...")

            scenario_dir = out_root / f"{cond_tag}_sev{sev:.1f}"
            scen_img_dir = scenario_dir / "images" / "val"
            scen_lbl_dir = scenario_dir / "labels" / "val"
            scen_img_dir.mkdir(parents=True, exist_ok=True)
            scen_lbl_dir.mkdir(parents=True, exist_ok=True)

            scenario_preds_cache = {}
            total_slice_tp = 0
            total_slice_fp = 0
            total_slice_fn = 0
            ambiguity_flags_count = 0

            for p in img_files:
                # Generate controlled perturbed scenario
                gen_res = generator.generate(
                    image_path=str(p),
                    condition=cond,
                    domain=domain,
                    output_dir=str(scenario_dir / "raw_outputs"),
                    severity=sev,
                    seed=42
                )
                trans_img_path = Path(gen_res["output_image"])
                dest_img = scen_img_dir / trans_img_path.name
                if not dest_img.exists():
                    shutil.copy2(trans_img_path, dest_img)

                # Copy paired label (YOLO bounding box coordinates remain strictly preserved)
                src_lbl = val_label_dir / f"{p.stem}.txt"
                dest_lbl = scen_lbl_dir / f"{dest_img.stem}.txt"
                if src_lbl.exists() and not dest_lbl.exists():
                    shutil.copy2(src_lbl, dest_lbl)

                if gen_res.get("visual_ambiguity_flag"):
                    ambiguity_flags_count += 1

                # Run inference on perturbed image
                pred_res = model.predict(str(dest_img), conf=0.25, verbose=False)[0]
                preds = []
                for box in pred_res.boxes:
                    c = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].tolist()
                    orig_h, orig_w = pred_res.orig_shape
                    xmin, ymin, xmax, ymax = xyxy
                    w = (xmax - xmin) / orig_w
                    h = (ymax - ymin) / orig_h
                    cx = (xmin + xmax) / (2.0 * orig_w)
                    cy = (ymin + ymax) / (2.0 * orig_h)
                    preds.append({
                        "cls": c,
                        "name": class_names.get(c, str(c)),
                        "conf": conf,
                        "box_xywh": [cx, cy, w, h],
                        "box_xyxy": xyxy
                    })

                gt_boxes = parse_yolo_labels(src_lbl)
                tp, fp, fn, matched = compute_image_matches(gt_boxes, preds)
                total_slice_tp += tp
                total_slice_fp += fp
                total_slice_fn += fn

                base_rec = clean_records[p.stem]
                delta_fn = fn - base_rec["fn"]
                delta_fp = fp - base_rec["fp"]

                scenario_preds_cache[p.stem] = {
                    "trans_path": str(dest_img),
                    "preds": preds,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "delta_fn": delta_fn,
                    "delta_fp": delta_fp
                }

                # Record candidate failure cases
                if delta_fn > 0 or delta_fp > 1:
                    failure_cases_pool.append({
                        "stem": p.stem,
                        "orig_path": str(p),
                        "trans_path": str(dest_img),
                        "condition": cond,
                        "severity": sev,
                        "gt_boxes": gt_boxes,
                        "orig_preds": base_rec["preds"],
                        "trans_preds": preds,
                        "delta_fn": delta_fn,
                        "delta_fp": delta_fp,
                        "ambiguity_flag": gen_res.get("visual_ambiguity_flag", False)
                    })

            # Run full split metric evaluation via YOLO val
            scen_yaml_path = scenario_dir / "dataset.yaml"
            scen_yaml_data = {
                "path": str(scenario_dir.resolve()),
                "train": "images/val",
                "val": "images/val",
                "names": class_names
            }
            scen_yaml_path.write_text(yaml.dump(scen_yaml_data))

            s_val = model.val(
                data=str(scen_yaml_path),
                split="val",
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                verbose=False
            )

            p_val = float(s_val.box.mp)
            r_val = float(s_val.box.mr)
            map50_val = float(s_val.box.map50)
            map_val = float(s_val.box.map)

            delta_map50 = map50_val - baseline_metrics["mAP50"]
            delta_recall = r_val - baseline_metrics["recall"]

            slice_result = {
                "condition": cond,
                "severity": sev,
                "precision": p_val,
                "recall": r_val,
                "mAP50": map50_val,
                "mAP50_95": map_val,
                "delta_mAP50": delta_map50,
                "delta_recall": delta_recall,
                "total_tp": total_slice_tp,
                "total_fp": total_slice_fp,
                "total_fn": total_slice_fn,
                "ambiguity_flags_count": ambiguity_flags_count,
                "per_class": {}
            }

            for idx, cname in class_names.items():
                if idx < len(s_val.box.maps):
                    try:
                        p_c, r_c, ap50_c, ap_c = s_val.box.class_result(idx)
                        base_c = baseline_metrics["per_class"].get(cname, {})
                        slice_result["per_class"][cname] = {
                            "precision": float(p_c),
                            "recall": float(r_c),
                            "mAP50": float(ap50_c),
                            "mAP50_95": float(ap_c),
                            "delta_mAP50": float(ap50_c) - base_c.get("mAP50", 0.0),
                            "delta_recall": float(r_c) - base_c.get("recall", 0.0)
                        }
                    except Exception:
                        pass

            benchmark_results["scenarios"][cond][slice_key] = slice_result

            summary_rows.append({
                "Condition": cond,
                "Severity": sev,
                "Precision": p_val,
                "Recall": r_val,
                "mAP50": map50_val,
                "mAP50_95": map_val,
                "Delta_mAP50": delta_map50,
                "Delta_Recall": delta_recall,
                "Total_FP": total_slice_fp,
                "Total_FN": total_slice_fn
            })

            print(f"    mAP@50: {map50_val:.4f} (Delta: {delta_map50:+.4f}) | Recall: {r_val:.4f} (Delta: {delta_recall:+.4f}) | Missed GT (FN): {total_slice_fn}")

    # -------------------------------------------------------------------------
    # Step 3: Failure Analysis & Visualizations
    # -------------------------------------------------------------------------
    print("\n" + "-" * 50)
    print(" [3/3] Performing Failure Analysis & Rendering Visualizations")
    print("-" * 50)

    # Sort failure cases by largest missed ground-truth delta
    failure_cases_pool.sort(key=lambda x: (x["delta_fn"], x["delta_fp"]), reverse=True)
    top_failures = failure_cases_pool[:12]

    vis_dir = out_root / "failure_visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    saved_vis_paths = []
    if args.save_visuals:
        for idx, fc in enumerate(top_failures):
            vis_filename = f"failure_{idx+1:02d}_{fc['condition']}_sev{fc['severity']:.1f}_{fc['stem']}.png"
            vis_path = vis_dir / vis_filename
            draw_visual_comparison(
                orig_img_path=Path(fc["orig_path"]),
                trans_img_path=Path(fc["trans_path"]),
                gt_boxes=fc["gt_boxes"],
                orig_preds=fc["orig_preds"],
                trans_preds=fc["trans_preds"],
                class_names=class_names,
                out_save_path=vis_path,
                condition=fc["condition"],
                severity=fc["severity"]
            )
            saved_vis_paths.append(str(vis_path))
        print(f"[✓] Saved {len(saved_vis_paths)} side-by-side failure case visualizations to: {vis_dir}")

    # Identify most vulnerable classes
    class_degradations = {cname: [] for cname in class_names.values()}
    for cond, slices in benchmark_results["scenarios"].items():
        for s_key, s_data in slices.items():
            for cname, cm in s_data.get("per_class", {}).items():
                class_degradations[cname].append(cm.get("delta_mAP50", 0.0))

    avg_class_drop = {}
    for cname, drops in class_degradations.items():
        if drops:
            avg_class_drop[cname] = float(np.mean(drops))

    sorted_vulnerable_classes = sorted(avg_class_drop.items(), key=lambda x: x[1])

    # Rank conditions by severity impact
    condition_impacts = {}
    for cond, slices in benchmark_results["scenarios"].items():
        drops = [s["delta_mAP50"] for s in slices.values()]
        condition_impacts[cond] = float(np.mean(drops)) if drops else 0.0

    ranked_conditions = sorted(condition_impacts.items(), key=lambda x: x[1])

    benchmark_results["failure_analysis"] = {
        "ranked_conditions_by_impact": ranked_conditions,
        "vulnerable_classes_ranked": sorted_vulnerable_classes,
        "top_failure_cases_count": len(top_failures),
        "visual_failure_samples": saved_vis_paths
    }

    # Save JSON results
    json_path = out_root / "stress_benchmark_results.json"
    json_path.write_text(json.dumps(benchmark_results, indent=2))
    print(f"\n[✓] Detailed stress benchmark JSON saved to: {json_path}")

    # Save CSV summary
    csv_path = out_root / "stress_benchmark_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(r)
    print(f"[✓] Summary CSV saved to: {csv_path}")

    # Print Formatted Performance Degradation Table
    print("\n" + "=" * 80)
    print(f" {domain.upper()} PERCEPTION FAILURE STRESS BENCHMARK SUMMARY")
    print("=" * 80)
    header = f"{'Condition':<20} | {'Sev':<4} | {'mAP@50':<8} | {'Delta mAP':<10} | {'Recall':<8} | {'Delta Rec':<10} | {'FN (Missed)':<10}"
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        d_map = f"{r['Delta_mAP50']:+.4f}" if r["Severity"] > 0 else "BASELINE"
        d_rec = f"{r['Delta_Recall']:+.4f}" if r["Severity"] > 0 else "BASELINE"
        print(f"{r['Condition']:<20} | {r['Severity']:<4.1f} | {r['mAP50']:<8.4f} | {d_map:<10} | {r['Recall']:<8.4f} | {d_rec:<10} | {r['Total_FN']:<10}")
    print("=" * 80)

    print("\n--- Key Failure Insights ---")
    print(f"1. Most Destructive Transformation: {ranked_conditions[0][0]} (Average mAP drop: {ranked_conditions[0][1]:+.4f})")
    print(f"2. Most Vulnerable Object Class:   {sorted_vulnerable_classes[0][0]} (Average mAP drop: {sorted_vulnerable_classes[0][1]:+.4f})")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_stress_benchmark()
