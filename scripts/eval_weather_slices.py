#!/usr/bin/env python3
"""
IDD-AW Weather Slices Evaluation.
Evaluates perception robustness across individual weather conditions (FOG, RAIN, SNOW, LOWLIGHT)
using the shared evaluation pipeline.
"""

import sys
import json
import argparse
import tempfile
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Evaluate IDD-AW weather slices")
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO weights (.pt)")
    parser.add_argument("--config", type=str, default="configs/domain2_idd.yaml", help="Path to dataset config")
    parser.add_argument("--output-dir", type=str, default="experiments/domain2_driving/weather_slices", help="Output directory")
    args = parser.parse_args()

    weights_p = Path(args.weights)
    if not weights_p.exists():
        print(f"[✗] Error: Checkpoint not found: {weights_p}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[✗] Error: 'ultralytics' package is not installed in the active environment.")
        print("    Install dependencies via: pip install -r requirements.txt")
        sys.exit(1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_images_dir = Path("data/processed/idd_aw/images/val")
    val_labels_dir = Path("data/processed/idd_aw/labels/val")
    
    if not val_images_dir.exists():
        print(f"[✗] Error: Validation images directory not found: {val_images_dir}")
        sys.exit(1)

    weather_conditions = ["FOG", "RAIN", "SNOW", "LOWLIGHT"]
    summary_results = {}

    print("=" * 60)
    print(" IDD-AW Weather-Stratified Perception Evaluation")
    print(f" Checkpoint: {weights_p}")
    print("=" * 60)

    model = YOLO(str(weights_p))

    for weather in weather_conditions:
        # Collect all validation images for this weather
        weather_images = sorted(list(val_images_dir.glob(f"{weather}_*.png")) + list(val_images_dir.glob(f"{weather}_*.jpg")))
        print(f"\n[*] Evaluating condition: {weather} ({len(weather_images)} images)")
        
        if not weather_images:
            print(f"    [!] No images found for {weather}, skipping.")
            continue

        # Create temporary text file list for ultralytics validation
        with tempfile.NamedTemporaryFile("w", suffix=f"_{weather}.txt", delete=False) as f:
            for img_p in weather_images:
                f.write(f"{img_p.resolve()}\n")
            slice_list_path = f.name

        # Create temporary slice YAML pointing val to the text list
        with tempfile.NamedTemporaryFile("w", suffix=f"_{weather}.yaml", delete=False) as f:
            yaml_content = f"""
path: {Path.cwd().resolve()}
train: {slice_list_path}
val: {slice_list_path}
names:
  0: car
  1: motorcycle
  2: rider
  3: person
  4: bus
  5: truck
  6: auto_rickshaw
"""
            f.write(yaml_content)
            slice_yaml_path = f.name

        try:
            metrics = model.val(
                data=slice_yaml_path,
                split="val",
                imgsz=640,
                batch=16,
                verbose=False
            )

            slice_metrics = {
                "weather": weather,
                "image_count": len(weather_images),
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "mAP50": float(metrics.box.map50),
                "mAP50_95": float(metrics.box.map),
                "per_class": {}
            }

            for class_id, class_name in metrics.names.items():
                p = float(metrics.box.p[class_id]) if len(metrics.box.p) > class_id else None
                r = float(metrics.box.r[class_id]) if len(metrics.box.r) > class_id else None
                ap50 = float(metrics.box.ap50[class_id]) if len(metrics.box.ap50) > class_id else None
                ap = float(metrics.box.ap[class_id]) if len(metrics.box.ap) > class_id else None
                slice_metrics["per_class"][class_name] = {
                    "precision": p,
                    "recall": r,
                    "mAP50": ap50,
                    "mAP50_95": ap
                }

            summary_results[weather] = slice_metrics
            
            # Save individual slice json
            slice_json_path = out_dir / f"{weather.lower()}_eval.json"
            slice_json_path.write_text(json.dumps(slice_metrics, indent=2))
            print(f"    [✓] {weather} mAP@50: {metrics.box.map50*100:.2f}% | Precision: {metrics.box.mp*100:.2f}% | Recall: {metrics.box.mr*100:.2f}%")

        finally:
            Path(slice_list_path).unlink(missing_ok=True)
            Path(slice_yaml_path).unlink(missing_ok=True)

    summary_file = out_dir / "weather_slices_summary.json"
    summary_file.write_text(json.dumps(summary_results, indent=2))
    print(f"\n[✓] Weather slices evaluation complete! Results saved to: {summary_file}")

if __name__ == "__main__":
    main()
