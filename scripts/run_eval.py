#!/usr/bin/env python3
"""
Shared Evaluation Script for Perception Baselines across Domain 1 (PCB) and Domain 2 (Adverse Driving).
Logs mAP@50, mAP@50-95, precision, recall, and class-level breakdowns.
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.perception.metrics import evaluate_model

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLO detector on Domain 1 or Domain 2")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--config", type=str, required=True, help="Path to dataset YAML config (e.g., configs/domain1_pcb.yaml)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test", "train"], help="Dataset split to evaluate")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for validation")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for validation")
    parser.add_argument("--device", type=str, default=None, help="Device to run on (e.g. cpu, cuda, mps)")
    parser.add_argument("--output", type=str, default=None, help="Path to save evaluation summary JSON")
    return parser.parse_args()

def main():
    args = parse_args()
    print("=" * 60)
    print(" Perceptron Shared Model Evaluation")
    print("=" * 60)
    print(f"Weights: {args.weights}")
    print(f"Config:  {args.config}")
    print(f"Split:   {args.split}")
    print("=" * 60)

    results = evaluate_model(
        weights_path=args.weights,
        data_yaml=args.config,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        save_json_path=args.output
    )

    ov = results["overall"]
    print("\n--- Summary Performance Metrics ---")
    print(f"Precision: {ov['precision']:.4f}")
    print(f"Recall:    {ov['recall']:.4f}")
    print(f"mAP@50:    {ov['mAP50']:.4f}")
    print(f"mAP@50-95: {ov['mAP50_95']:.4f}")

    if results.get("per_class"):
        print("\n--- Per-Class Breakdown ---")
        header = f"{'Class':<16} | {'Precision':<10} | {'Recall':<10} | {'mAP@50':<10} | {'mAP@50-95':<10}"
        print(header)
        print("-" * len(header))
        for cname, cm in results["per_class"].items():
            p = f"{cm['precision']:.4f}" if cm['precision'] is not None else "N/A"
            r = f"{cm['recall']:.4f}" if cm['recall'] is not None else "N/A"
            ap50 = f"{cm['mAP50']:.4f}" if cm['mAP50'] is not None else "N/A"
            ap = f"{cm['mAP50_95']:.4f}" if cm['mAP50_95'] is not None else "N/A"
            print(f"{cname:<16} | {p:<10} | {r:<10} | {ap50:<10} | {ap:<10}")

    if args.output:
        print(f"\n[✓] Detailed evaluation metrics saved to: {args.output}")

if __name__ == "__main__":
    main()
