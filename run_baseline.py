#!/usr/bin/env python3
"""
Baseline Perception Model Trainer for Perceptron (Dual-Domain: PCB & Adverse Driving).
Supports auto-resuming from checkpoints, device configuration, and domain parameterization.
"""

import argparse
import sys
from pathlib import Path
from ultralytics import YOLO

DOMAIN_CONFIGS = {
    "pcb": "configs/domain1_pcb.yaml",
    "driving": "configs/domain2_idd.yaml",
    "idd": "configs/domain2_idd.yaml",
    "idd_aw": "configs/domain2_idd.yaml"
}

def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline YOLO detector on specified domain")
    parser.add_argument("--domain", type=str, default="driving", choices=["pcb", "driving", "idd", "idd_aw"], help="Target domain")
    parser.add_argument("--config", type=str, default=None, help="Explicit path to dataset YAML config (overrides --domain)")
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="Base model weights or architecture")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution for training")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default=None, help="Device to train on (e.g., cpu, cuda, mps)")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint if exists")
    parser.add_argument("--name", type=str, default="baseline_run", help="Experiment name")
    return parser.parse_args()

def main():
    args = parse_args()

    # Determine config file
    config_path = args.config or DOMAIN_CONFIGS.get(args.domain)
    domain_key = args.domain if not args.config else Path(config_path).stem
    project_dir = f"experiments/{domain_key}"

    print("=" * 60)
    print(" Perceptron Baseline Detector Training")
    print("=" * 60)
    print(f"Domain:      {domain_key}")
    print(f"Config:      {config_path}")
    print(f"Project Dir: {project_dir}")
    print(f"Name:        {args.name}")
    print(f"Epochs:      {args.epochs}")
    print(f"Batch Size:  {args.batch}")
    print("=" * 60)

    last_pt_candidates = [
        Path(f"runs/detect/{project_dir}/{args.name}/weights/last.pt"),
        Path(f"{project_dir}/{args.name}/weights/last.pt")
    ]
    last_pt = next((p for p in last_pt_candidates if p.exists()), None)

    if (args.resume or last_pt is not None) and last_pt is not None:
        print(f"[+] Found existing checkpoint. Resuming from: {last_pt}")
        model = YOLO(str(last_pt))
        model.train(resume=True)
    else:
        print(f"[+] Initializing new training run from: {args.model}")
        model = YOLO(args.model)
        train_args = {
            "data": config_path,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "project": project_dir,
            "name": args.name,
            "save": True,
            "plots": True
        }
        if args.device is not None:
            train_args["device"] = args.device

        model.train(**train_args)

    print("\n[✓] Training complete. Run `python scripts/run_eval.py` to evaluate the best checkpoint.")

if __name__ == "__main__":
    main()
