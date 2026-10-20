"""
Shared evaluation and metrics extraction module for YOLO perception models across domains.
Computes mAP@50, mAP@50-95, precision, recall, and per-class breakdown.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from ultralytics import YOLO

def evaluate_model(
    weights_path: str,
    data_yaml: str,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 16,
    device: Optional[str] = None,
    save_json_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Evaluates a trained YOLO checkpoint on a specified dataset split.
    Works for any domain configuration without code duplication.

    Args:
        weights_path: Path to the .pt model weights file.
        data_yaml: Path to the domain YAML config file (e.g. configs/domain1_pcb.yaml).
        split: Dataset split to evaluate ('val' or 'test').
        imgsz: Image resolution.
        batch: Batch size for validation.
        device: Device string ('cuda', 'mps', 'cpu', or None for auto).
        save_json_path: Optional file path to persist evaluation results as JSON.

    Returns:
        Dictionary containing overall and per-class metrics.
    """
    weights = Path(weights_path)
    if not weights.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {weights_path}")

    model = YOLO(str(weights))
    val_args = {
        "data": data_yaml,
        "split": split,
        "imgsz": imgsz,
        "batch": batch,
        "verbose": False
    }
    if device is not None:
        val_args["device"] = device

    metrics = model.val(**val_args)

    # Extract overall metrics
    results = {
        "weights": str(weights_path),
        "data_config": str(data_yaml),
        "split": split,
        "overall": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map)
        },
        "per_class": {}
    }

    # Extract per-class metrics if available
    class_names = metrics.names
    ap50_per_class = metrics.box.ap50
    ap_per_class = metrics.box.ap
    p_per_class = metrics.box.p
    r_per_class = metrics.box.r

    for class_id, class_name in class_names.items():
        results["per_class"][class_name] = {
            "class_id": int(class_id),
            "precision": float(p_per_class[class_id]) if len(p_per_class) > class_id else None,
            "recall": float(r_per_class[class_id]) if len(r_per_class) > class_id else None,
            "mAP50": float(ap50_per_class[class_id]) if len(ap50_per_class) > class_id else None,
            "mAP50_95": float(ap_per_class[class_id]) if len(ap_per_class) > class_id else None
        }

    if save_json_path:
        out_file = Path(save_json_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    return results
