"""Deterministic one-to-one matching of object detections to ground truth.

Coordinates are absolute XYXY pixel coordinates in the original image space.
The matcher is class-agnostic for assignment so that wrong-class predictions
can be identified instead of being misreported as a simultaneous FP + FN.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple


def _bbox(item: Dict[str, Any]) -> Tuple[float, float, float, float]:
    box = item.get("bbox_xyxy")
    if box is None:
        raise ValueError("Each prediction/annotation must contain 'bbox_xyxy'.")
    if len(box) != 4:
        raise ValueError("'bbox_xyxy' must contain exactly four coordinates.")
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid XYXY box: {box}")
    return x1, y1, x2, y2


def intersection_over_union(a: Sequence[float], b: Sequence[float]) -> float:
    """Calculate IoU for two absolute XYXY boxes."""
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(
    predictions: Sequence[Dict[str, Any]],
    ground_truth: Sequence[Dict[str, Any]],
    iou_threshold: float = 0.50,
    localization_iou_threshold: float = 0.10,
    duplicate_iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Match predictions and GT one-to-one and classify observable errors.

    Matching is class-agnostic and greedy by descending IoU. For typical
    object-detection outputs this is deterministic and dependency-free.
    For benchmark-grade COCO metrics, use the evaluator in Ultralytics;
    this routine is for per-image hard-case diagnosis, not mAP calculation.
    """
    for name, threshold in (
        ("iou_threshold", iou_threshold),
        ("localization_iou_threshold", localization_iou_threshold),
        ("duplicate_iou_threshold", duplicate_iou_threshold),
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"{name} must be in [0, 1].")
    if localization_iou_threshold > iou_threshold:
        raise ValueError("localization_iou_threshold cannot exceed iou_threshold.")

    pred_boxes = [_bbox(p) for p in predictions]
    gt_boxes = [_bbox(g) for g in ground_truth]

    candidates = []
    for pi, pbox in enumerate(pred_boxes):
        for gi, gbox in enumerate(gt_boxes):
            overlap = intersection_over_union(pbox, gbox)
            if overlap >= iou_threshold:
                candidates.append((overlap, pi, gi))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))

    used_predictions, used_gt = set(), set()
    matches = []
    for overlap, pi, gi in candidates:
        if pi in used_predictions or gi in used_gt:
            continue
        used_predictions.add(pi)
        used_gt.add(gi)
        pred_class = int(predictions[pi]["class_id"])
        gt_class = int(ground_truth[gi]["class_id"])
        matches.append({
            "prediction_index": pi,
            "ground_truth_index": gi,
            "iou": round(overlap, 6),
            "prediction_class_id": pred_class,
            "ground_truth_class_id": gt_class,
            "correct_class": pred_class == gt_class,
            "error_type": None if pred_class == gt_class else "wrong_class",
        })

    failures: List[Dict[str, Any]] = []
    for match in matches:
        if match["error_type"]:
            failures.append({
                "error_type": "wrong_class",
                "prediction_indices": [match["prediction_index"]],
                "ground_truth_indices": [match["ground_truth_index"]],
                "iou": match["iou"],
                "details": "Spatially matched prediction has a different class.",
            })

    unmatched_gt = [i for i in range(len(ground_truth)) if i not in used_gt]
    unmatched_pred = [i for i in range(len(predictions)) if i not in used_predictions]

    # A low-overlap prediction of the correct class is evidence of localization
    # error rather than a completely missed object.
    localization_gt = set()
    for gi in unmatched_gt:
        same_class_overlaps = [
            (intersection_over_union(pred_boxes[pi], gt_boxes[gi]), pi)
            for pi in unmatched_pred
            if int(predictions[pi]["class_id"]) == int(ground_truth[gi]["class_id"])
        ]
        best = max(same_class_overlaps, default=(0.0, None))
        if best[0] >= localization_iou_threshold:
            localization_gt.add(gi)
            failures.append({
                "error_type": "localization_error",
                "prediction_indices": [best[1]],
                "ground_truth_indices": [gi],
                "iou": round(best[0], 6),
                "details": "Same-class prediction overlaps the object, but below the matching IoU threshold.",
            })
            unmatched_pred.remove(best[1])

    # Remaining predictions overlapping already matched GT are duplicates.
    duplicate_predictions = set()
    for pi in unmatched_pred:
        overlaps = [
            (intersection_over_union(pred_boxes[pi], gt_boxes[gi]), gi)
            for gi in used_gt
        ]
        best = max(overlaps, default=(0.0, None))
        if best[0] >= duplicate_iou_threshold:
            duplicate_predictions.add(pi)
            failures.append({
                "error_type": "duplicate_detection",
                "prediction_indices": [pi],
                "ground_truth_indices": [best[1]],
                "iou": round(best[0], 6),
                "details": "An additional prediction overlaps an object already assigned to another prediction.",
            })

    for gi in unmatched_gt:
        if gi not in localization_gt:
            failures.append({
                "error_type": "missed_detection",
                "prediction_indices": [],
                "ground_truth_indices": [gi],
                "iou": None,
                "details": "No prediction matched this ground-truth object.",
            })

    for pi in unmatched_pred:
        if pi not in duplicate_predictions:
            failures.append({
                "error_type": "false_positive",
                "prediction_indices": [pi],
                "ground_truth_indices": [],
                "iou": None,
                "details": "Prediction has no corresponding ground-truth object.",
            })

    counts: Dict[str, int] = {}
    for failure in failures:
        counts[failure["error_type"]] = counts.get(failure["error_type"], 0) + 1

    return {
        "matches": matches,
        "failures": failures,
        "failure_counts": counts,
        "unmatched_prediction_indices": unmatched_pred,
        "unmatched_ground_truth_indices": unmatched_gt,
        "is_failure": bool(failures),
        "matching_config": {
            "iou_threshold": iou_threshold,
            "localization_iou_threshold": localization_iou_threshold,
            "duplicate_iou_threshold": duplicate_iou_threshold,
        },
    }
