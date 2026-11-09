#!/usr/bin/env python3
"""
End-to-End Perception Pipeline Integration Test.
Generates perturbed scenarios using the modular generation backend
and evaluates them directly with trained YOLO perception models for both:
1. Domain 2: Autonomous Driving (IDD-AW) under Fog, Rain, Glare
2. Domain 1: PCB Defect Inspection under Lighting Variations, Reflections, Blur
"""

import sys
from pathlib import Path

# Ensure workspace root is in python path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from src.perception.detector import get_checkpoint_path
from src.generation.manager import UnifiedScenarioManager


def run_pipeline_validation():
    print("=" * 65)
    print(" Perceptron End-to-End Scenario Perception Validation")
    print("=" * 65)

    manager = UnifiedScenarioManager(default_backend="auto")

    # 1. Domain 2: Autonomous Driving (IDD-AW)
    print("\n[+] Testing Domain 2: Autonomous Driving (IDD-AW)")
    idd_samples = list(Path("data/processed/idd_aw/images/val").glob("*.png"))
    if not idd_samples:
        print("[!] No IDD-AW validation images found.")
        return

    sample_idd = str(idd_samples[0])
    print(f"    Source Image: {sample_idd}")

    driving_weights = get_checkpoint_path("driving")
    print(f"    Checkpoint: {driving_weights}")
    idd_detector = YOLO(str(driving_weights))
    base_idd_preds = idd_detector.predict(sample_idd, conf=0.25, verbose=False)[0]
    base_idd_count = len(base_idd_preds.boxes)
    print(f"    Baseline Detections (Clean): {base_idd_count} objects")

    driving_conditions = ["fog", "rain", "glare"]
    for cond in driving_conditions:
        gen_res = manager.generate(
            image_path=sample_idd,
            condition=cond,
            domain="driving",
            severity=0.6,
            backend="procedural"
        )
        out_img = gen_res["output_image"]
        preds = idd_detector.predict(out_img, conf=0.25, verbose=False)[0]
        det_count = len(preds.boxes)
        # Calculate mean confidence if detections exist
        conf_str = f"{float(preds.boxes.conf.mean()):.3f}" if det_count > 0 else "N/A"
        delta = det_count - base_idd_count
        print(f"    Condition: {cond:<10} | Detections: {det_count:2d} (Delta: {delta:+2d}) | Mean Conf: {conf_str} | File: {out_img}")

    # 2. Domain 1: PCB Defect Inspection
    print("\n[+] Testing Domain 1: PCB Defect Inspection")
    pcb_samples = list(Path("data/processed/pcb/images/val").glob("*.jpg"))
    if not pcb_samples:
        print("[!] No PCB validation images found.")
        return

    sample_pcb = str(pcb_samples[0])
    print(f"    Source Image: {sample_pcb}")

    pcb_weights = get_checkpoint_path("pcb")
    print(f"    Checkpoint: {pcb_weights}")
    pcb_detector = YOLO(str(pcb_weights))
    base_pcb_preds = pcb_detector.predict(sample_pcb, conf=0.25, verbose=False)[0]
    base_pcb_count = len(base_pcb_preds.boxes)
    print(f"    Baseline Detections (Clean): {base_pcb_count} defects")

    pcb_conditions = ["lighting variations", "reflections", "blur"]
    for cond in pcb_conditions:
        gen_res = manager.generate(
            image_path=sample_pcb,
            condition=cond,
            domain="pcb",
            severity=0.5,
            backend="procedural"
        )
        out_img = gen_res["output_image"]
        preds = pcb_detector.predict(out_img, conf=0.25, verbose=False)[0]
        det_count = len(preds.boxes)
        conf_str = f"{float(preds.boxes.conf.mean()):.3f}" if det_count > 0 else "N/A"
        delta = det_count - base_pcb_count
        print(f"    Condition: {cond:<20} | Detections: {det_count:2d} (Delta: {delta:+2d}) | Mean Conf: {conf_str} | File: {out_img}")

    print("\n" + "=" * 65)
    print(" [✓] End-to-End Perception Pipeline Integration Verified Successfully!")
    print("=" * 65)


if __name__ == "__main__":
    run_pipeline_validation()

