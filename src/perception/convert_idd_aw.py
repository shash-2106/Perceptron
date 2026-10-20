#!/usr/bin/env python3
"""
IDD-AW (Indian Driving Dataset under Adverse Weather) YOLO Preprocessor.
Converts polygon annotations from IDD-AW JSON masks into normalized YOLO format:
  class_id center_x center_y width height (normalized to [0, 1])

Preserves official benchmark train and validation splits:
  - data/raw/IDDAW/train -> data/processed/idd_aw/images/train, labels/train
  - data/raw/IDDAW/val   -> data/processed/idd_aw/images/val,   labels/val
Collision-free naming: {WEATHER}_{SEQ}_{FRAME_ID}.png
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple, Optional, Any

# Canonical target classes for Domain 2 (configs/domain2_idd.yaml)
DEFAULT_CLASS_MAPPING = {
    "car": 0,
    "motorcycle": 1,
    "motor_bike": 1,
    "motorbike": 1,
    "two_wheeler": 1,
    "rider": 2,
    "person": 3,
    "pedestrian": 3,
    "bus": 4,
    "truck": 5,
    "auto_rickshaw": 6,
    "autorickshaw": 6,
    "auto": 6,
    "three_wheeler": 6
}

CLASS_NAMES = {
    0: "car",
    1: "motorcycle",
    2: "rider",
    3: "person",
    4: "bus",
    5: "truck",
    6: "auto_rickshaw"
}

def parse_idd_mask_json(json_path: Path, class_mapping: Dict[str, int]) -> Tuple[Tuple[int, int], List[Tuple[int, float, float, float, float]]]:
    """Parses IDD-AW segmentation JSON containing polygon annotations."""
    with open(json_path, "r") as f:
        data = json.load(f)

    img_w = data.get("imgWidth", 2048)
    img_h = data.get("imgHeight", 1536)
    boxes = []

    for obj in data.get("objects", []):
        raw_label = obj.get("label", "").strip().lower()
        if raw_label not in class_mapping:
            continue
        class_id = class_mapping[raw_label]

        if "polygon" in obj:
            poly = obj["polygon"]
            if len(poly) >= 3:
                xs = [pt[0] for pt in poly]
                ys = [pt[1] for pt in poly]
                xmin = float(min(xs))
                xmax = float(max(xs))
                ymin = float(min(ys))
                ymax = float(max(ys))
                boxes.append((class_id, xmin, ymin, xmax, ymax))
        elif "bbox" in obj:
            bbox = obj["bbox"]
            if len(bbox) == 4:
                xmin, ymin, xmax, ymax = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                if xmax < xmin:
                    xmin, xmax = xmax, xmin
                if ymax < ymin:
                    ymin, ymax = ymax, ymin
                boxes.append((class_id, xmin, ymin, xmax, ymax))

    return (img_w, img_h), boxes

def normalize_yolo(box: Tuple[int, float, float, float, float], img_w: int, img_h: int) -> Optional[str]:
    """Converts (class_id, xmin, ymin, xmax, ymax) into normalized YOLO string."""
    class_id, xmin, ymin, xmax, ymax = box
    xmin = max(0.0, min(float(xmin), float(img_w)))
    xmax = max(0.0, min(float(xmax), float(img_w)))
    ymin = max(0.0, min(float(ymin), float(img_h)))
    ymax = max(0.0, min(float(ymax), float(img_h)))

    w = xmax - xmin
    h = ymax - ymin
    # Filter out degenerate 1-pixel boxes
    if w <= 2.0 or h <= 2.0:
        return None

    cx = xmin + w / 2.0
    cy = ymin + h / 2.0

    norm_cx = max(0.0, min(1.0, cx / img_w))
    norm_cy = max(0.0, min(1.0, cy / img_h))
    norm_w = max(0.0, min(1.0, w / img_w))
    norm_h = max(0.0, min(1.0, h / img_h))

    return f"{class_id} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}\n"

def convert_iddaw_dataset(
    raw_dir: str = "data/raw/IDDAW",
    output_dir: str = "data/processed/idd_aw",
    copy_images: bool = False
) -> Dict[str, Any]:
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        # Check alternative path
        alt_path = Path("data/raw/idd_aw/IDDAW")
        if alt_path.exists():
            raw_path = alt_path
        else:
            raise FileNotFoundError(f"Raw IDDAW directory not found at {raw_dir} or {alt_path}")

    out_path = Path(output_dir)
    print("=" * 65)
    print(" IDD-AW to YOLO Dataset Preprocessor")
    print("=" * 65)
    print(f"Source Directory: {raw_path}")
    print(f"Output Directory: {out_path}")
    print("=" * 65)

    for split in ["train", "val"]:
        (out_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {
        "train": {"images": 0, "boxes": 0, "classes": Counter(), "weather": Counter()},
        "val": {"images": 0, "boxes": 0, "classes": Counter(), "weather": Counter()}
    }

    for split in ["train", "val"]:
        split_dir = raw_path / split
        if not split_dir.exists():
            print(f"[!] Warning: {split_dir} does not exist.")
            continue

        rgb_images = sorted(list(split_dir.rglob("*_rgb.png")))
        print(f"\nProcessing {split.upper()} split ({len(rgb_images)} images)...")

        for img_p in rgb_images:
            # Hierarchy: .../<split>/<WEATHER>/rgb/<SEQ>/<FRAME>_rgb.png
            try:
                seq_id = img_p.parent.name
                rgb_dir = img_p.parent.parent
                weather_type = rgb_dir.parent.name
                gt_seg_dir = rgb_dir.parent / "gtSeg" / seq_id
                mask_p = gt_seg_dir / img_p.name.replace("_rgb.png", "_mask.json")
            except Exception:
                continue

            # Collision-free unique sample name
            sample_id = f"{weather_type}_{seq_id}_{img_p.stem.replace('_rgb', '')}"
            dst_img = out_path / "images" / split / f"{sample_id}.png"
            dst_lbl = out_path / "labels" / split / f"{sample_id}.txt"

            boxes = []
            img_dims = (2048, 1536)
            if mask_p.exists():
                img_dims, raw_boxes = parse_idd_mask_json(mask_p, DEFAULT_CLASS_MAPPING)
                for box in raw_boxes:
                    line = normalize_yolo(box, img_dims[0], img_dims[1])
                    if line:
                        boxes.append((box[0], line))

            # Write label file (even if empty to register negative background images)
            with open(dst_lbl, "w") as f:
                for cls_id, line in boxes:
                    f.write(line)
                    stats[split]["classes"][cls_id] += 1

            stats[split]["boxes"] += len(boxes)
            stats[split]["images"] += 1
            stats[split]["weather"][weather_type] += 1

            # Link or copy image
            if not dst_img.exists():
                if copy_images:
                    shutil.copy2(img_p, dst_img)
                else:
                    try:
                        os.symlink(img_p.resolve(), dst_img)
                    except OSError:
                        shutil.copy2(img_p, dst_img)

        print(f"  [✓] {split.upper()}: {stats[split]['images']} images, {stats[split]['boxes']} bounding boxes")

    print("\n" + "=" * 65)
    print(" PREPROCESSING SUMMARY REPORT")
    print("=" * 65)
    print(f"Total Images: {stats['train']['images'] + stats['val']['images']}")
    print(f"  - Train: {stats['train']['images']} images ({stats['train']['boxes']} instances)")
    print(f"  - Val:   {stats['val']['images']} images ({stats['val']['boxes']} instances)")

    print("\nInstances per Class:")
    for cls_id in sorted(CLASS_NAMES.keys()):
        cname = CLASS_NAMES[cls_id]
        tr_c = stats["train"]["classes"][cls_id]
        va_c = stats["val"]["classes"][cls_id]
        print(f"  [{cls_id}] {cname:<14} | Train: {tr_c:>6} | Val: {va_c:>5} | Total: {tr_c + va_c:>6}")

    print("\nImages per Weather Condition:")
    all_weather = set(stats["train"]["weather"].keys()) | set(stats["val"]["weather"].keys())
    for w in sorted(all_weather):
        tr_w = stats["train"]["weather"][w]
        va_w = stats["val"]["weather"][w]
        print(f"  {w:<12} | Train: {tr_w:>5} | Val: {va_w:>4} | Total: {tr_w + va_w:>5}")
    print("=" * 65)

    return stats

def main():
    parser = argparse.ArgumentParser(description="Convert IDD-AW dataset to YOLO format")
    parser.add_argument("--raw_dir", type=str, default="data/raw/IDDAW", help="Path to unzipped IDDAW folder")
    parser.add_argument("--output_dir", type=str, default="data/processed/idd_aw", help="Target processed directory")
    parser.add_argument("--copy", action="store_true", help="Copy images instead of creating symlinks")
    args = parser.parse_args()

    convert_iddaw_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        copy_images=args.copy
    )

if __name__ == "__main__":
    main()
