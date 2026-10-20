#!/usr/bin/env python3
"""
Live Experiment Metrics Tracker.
Monitors Ultralytics results.csv and writes live markdown metrics tables for dashboards.
"""

import csv
import time
import argparse
from datetime import datetime
from pathlib import Path

def update_summary(results_csv_path: str, summary_md_path: str, exp_name: str, total_epochs: int = 15):
    csv_p = Path(results_csv_path)
    if not csv_p.exists():
        return

    try:
        with open(csv_p, "r") as f:
            reader = csv.DictReader(f)
            reader.fieldnames = [name.strip() for name in (reader.fieldnames or [])]
            rows = list(reader)

        if not rows:
            return

        lines = [
            f"# Live Experiment Metrics Tracker\n\n",
            f"**Experiment**: `{exp_name}`  \n",
            f"**Last Sync**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n",
            f"**Total Completed Epochs**: {len(rows)} / {total_epochs}  \n\n",
            "| Epoch | Train Box Loss | Train Cls Loss | Precision | Recall | mAP@50 | mAP@50-95 |\n",
            "|---|---|---|---|---|---|---|\n",
        ]

        for row in rows:
            epoch = row.get("epoch", "").strip()
            box_loss = f"{float(row.get('train/box_loss', 0)):.4f}"
            cls_loss = f"{float(row.get('train/cls_loss', 0)):.4f}"
            p = f"{float(row.get('metrics/precision(B)', 0)):.4f}"
            r = f"{float(row.get('metrics/recall(B)', 0)):.4f}"
            map50 = f"{float(row.get('metrics/mAP50(B)', 0)):.4f}"
            map50_95 = f"{float(row.get('metrics/mAP50-95(B)', 0)):.4f}"
            lines.append(f"| {epoch} | {box_loss} | {cls_loss} | {p} | {r} | {map50} | {map50_95} |\n")

        summary_p = Path(summary_md_path)
        summary_p.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_p, "w") as f:
            f.writelines(lines)
    except Exception as e:
        print(f"Error syncing metrics: {e}")

def main():
    parser = argparse.ArgumentParser(description="Live metrics tracker for YOLO experiments")
    parser.add_argument("--domain", type=str, default="driving", choices=["pcb", "driving"])
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()

    if args.domain == "pcb":
        csv_path = args.csv or "runs/detect/experiments/domain1_pcb/baseline_run/results.csv"
        out_path = args.output or "experiments/domain1_pcb/live_metrics.md"
        exp_name = "domain1_pcb / baseline_run"
    else:
        csv_path = args.csv or "runs/detect/experiments/driving/baseline_run/results.csv"
        out_path = args.output or "experiments/domain2_driving/live_metrics.md"
        exp_name = "domain2_driving / baseline_run"

    print(f"Tracking: {csv_path} -> {out_path} (every {args.interval}s)")
    while True:
        update_summary(csv_path, out_path, exp_name, total_epochs=args.epochs)
        time.sleep(args.interval)

if __name__ == "__main__":
    main()
