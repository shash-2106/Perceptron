"""
Perception model inference and detector interface.
Wraps Ultralytics YOLO models to produce standardized detections for downstream agent verification.
"""

from pathlib import Path
from typing import List, Dict, Any, Union, Optional
from PIL import Image
from ultralytics import YOLO

def get_checkpoint_path(domain: str) -> Path:
    """
    Resolves domain-specific trained model checkpoint.
    Fails explicitly if the trained checkpoint is missing.
    """
    d = domain.lower().strip()
    if d in ("driving", "idd", "idd_aw"):
        ckpt = Path("best.pt")
        if not ckpt.exists():
            raise FileNotFoundError(
                "Missing trained IDD-AW driving checkpoint: 'best.pt' at repository root. "
                "Silent substitution with generic pretrained weights is strictly disallowed."
            )
        return ckpt
    elif d in ("pcb", "defect"):
        ckpt = Path("experiments/domain1_pcb/best.pt")
        if not ckpt.exists():
            raise FileNotFoundError(
                "Missing trained PCB checkpoint: 'experiments/domain1_pcb/best.pt'. "
                "Silent substitution with generic pretrained weights is strictly disallowed."
            )
        return ckpt
    else:
        raise ValueError(f"Unknown domain '{domain}'. Expected 'driving' or 'pcb'.")


class YOLODetector:
    """
    Standardized inference wrapper for YOLO perception models across domains.
    """
    def __init__(self, weights_path: str, conf_threshold: float = 0.25, iou_threshold: float = 0.45, device: Optional[str] = None):
        weights = Path(weights_path)
        if not weights.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        self.model = YOLO(str(weights))
        self.conf = conf_threshold
        self.iou = iou_threshold
        self.device = device
        self.names = self.model.names

    def predict(self, source: Union[str, Path, Image.Image], save: bool = False, save_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Runs inference on an image and returns structured detection objects.

        Returns:
            List of dicts: [
                {
                    "class_id": int,
                    "class_name": str,
                    "confidence": float,
                    "bbox_xyxy": [float, float, float, float],
                    "bbox_normalized": [cx, cy, w, h]
                }, ...
            ]
        """
        results = self.model.predict(
            source=source,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            save=save,
            project=save_dir if save_dir else "runs/predict",
            verbose=False
        )

        detections = []
        if not results:
            return detections

        res = results[0]
        orig_w, orig_h = res.orig_shape[1], res.orig_shape[0]

        for box in res.boxes:
            xyxy = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            cls_name = self.names.get(cls_id, str(cls_id))

            # Normalized center_x, center_y, width, height
            xmin, ymin, xmax, ymax = xyxy
            w = (xmax - xmin) / orig_w
            h = (ymax - ymin) / orig_h
            cx = (xmin + xmax) / (2.0 * orig_w)
            cy = (ymin + ymax) / (2.0 * orig_h)

            detections.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "bbox_xyxy": [round(c, 2) for c in xyxy],
                "bbox_normalized": [round(cx, 4), round(cy, 4), round(w, 4), round(h, 4)]
            })

        return detections
