#!/usr/bin/env python3
"""Run IDD fixed/random/adaptive discovery, then train all three arms."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.adapters import DrivingAdapter
from src.agent.matched_budget_training import train_comparison_arms
from src.agent.orchestration_comparison import run_policy_orchestration_comparison
from src.agent.orchestration_state import AgentCampaignConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", type=Path,
                        default=PROJECT_ROOT / "configs/person1_frozen_idd_training_eval.yaml")
    parser.add_argument("--campaign-id", default="idd-matched-budget")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts/matched_budget")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--images-per-iteration", type=int, default=8)
    parser.add_argument("--severity", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    frozen = yaml.safe_load(args.training_config.read_text(encoding="utf-8"))
    control = frozen["experiment_control"]
    train = dict(frozen["training"])
    train["device"] = args.device
    config = AgentCampaignConfig(
        campaign_id=args.campaign_id,
        domain="driving",
        objective="discover_failures",
        selection_policy="adaptive",
        max_iterations=args.iterations,
        dataset_config=control["dataset_config"],
        dataset_split="train",
        transformations=["fog", "rain", "low_light"],
        images_per_iteration=args.images_per_iteration,
        seed=int(control["seed"]),
        output_dir=str(args.output_dir / "discovery"),
        severity=args.severity,
        checkpoint_path=control["base_checkpoint_path"],
    )
    comparison_path = args.output_dir / "policy_comparison.json"
    comparison = run_policy_orchestration_comparison(
        config,
        {"driving": DrivingAdapter()},
        output_path=comparison_path,
    )
    if comparison["status"] != "passed":
        print(json.dumps(comparison["validation"], indent=2), file=sys.stderr)
        return 2

    training = train_comparison_arms(
        comparison,
        split_path=Path(comparison["eligible_pool"]["split_path"]),
        parent_checkpoint=(PROJECT_ROOT / control["base_checkpoint_path"]).resolve(),
        output_dir=args.output_dir / "training",
        training=train,
        replay_ratio=float(frozen["continual_learning_and_replay"]["replay_ratio"]),
    )
    result = {**comparison, **training}
    comparison_path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(comparison_path),
                      "checkpoints": {arm: data["candidate_checkpoint"]
                                      for arm, data in result["training_arms"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
