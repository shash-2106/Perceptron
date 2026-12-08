#!/usr/bin/env python3
"""Evaluate matched-budget IDD candidates against the frozen IDD-R0 baseline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.closed_loop import evaluation, perception
from src.closed_loop.store import Store, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path,
                        default=PROJECT_ROOT / "artifacts/matched_budget/policy_comparison.json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    frozen_manifest = PROJECT_ROOT / "experiments/phase2/manifests/phase2-idd-v1.json"
    baseline_report = PROJECT_ROOT / "experiments/phase2/metrics/IDD-R0.json"
    items = json.loads(frozen_manifest.read_text(encoding="utf-8"))["items"]
    baseline = json.loads(baseline_report.read_text(encoding="utf-8"))
    output = {
        "schema_version": "1.0",
        "comparison": str(args.comparison.resolve()),
        "heldout_manifest": str(frozen_manifest),
        "arms": {},
    }

    for arm, record in comparison["training_arms"].items():
        checkpoint = Path(record["candidate_checkpoint"]).resolve()
        db_path = PROJECT_ROOT / "artifacts/matched_budget" / f"evaluation_{arm}.db"
        store = Store(db_path)
        store.ensure_base_model("idd")
        version = f"matched-{arm}"
        store.register_model(version, "idd", checkpoint, "idd-base", arm, "candidate")
        after_items = evaluation.evaluate_items(
            store, version, "idd", items, device=args.device,
        )
        stressed, clean = evaluation.split_sets(after_items)
        after = {"stressed": perception.aggregate(stressed), "clean": perception.aggregate(clean)}
        recovery = evaluation.compare(baseline["results"], after_items)
        gate = evaluation.gate(
            baseline["summary"]["stressed"], after["stressed"],
            baseline["summary"]["clean"], after["clean"], recovery,
            before_items=baseline["results"], after_items=after_items,
        )
        output["arms"][arm] = {
            "checkpoint": str(checkpoint),
            "sha256": sha256_file(checkpoint),
            "before": baseline["summary"],
            "after": after,
            "recovery": recovery["totals"],
            "gate": gate,
        }

    output_path = args.comparison.with_name("regression_evaluation.json")
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for arm, result in output["arms"].items():
        print(f"{arm}: gate={result['gate']['status']} "
              f"clean_f1={result['after']['clean']['f1']:.4f} "
              f"stressed_f1={result['after']['stressed']['f1']:.4f} "
              f"recovered={result['recovery']['recovered']}")
    print(f"saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
