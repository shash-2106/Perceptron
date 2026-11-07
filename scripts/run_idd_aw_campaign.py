"""Run a 10-iteration LangGraph stress-test campaign on actual IDD-AW val data."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.agent.idd_aw_dataset_graph import build_idd_aw_dataset_graph


def parse_args():
    parser = argparse.ArgumentParser(description="Run a dataset-backed IDD-AW adverse-condition campaign")
    parser.add_argument("--config", default="configs/domain2_idd.yaml")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="artifacts/idd_aw_campaigns")
    parser.add_argument("--weights", default=None, help="Optional compatible IDD-AW driving .pt checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    graph, initial_state = build_idd_aw_dataset_graph(
        config_path=args.config,
        split=args.split,
        output_dir=args.output_dir,
        max_iterations=args.max_iterations,
        seed=args.seed,
        weights_path=args.weights,
    )
    result = graph.invoke(initial_state)
    print("\nIDD-AW LANGGRAPH CAMPAIGN")
    print("=" * 56)
    print(f"Campaign:            {result['campaign_id']}")
    print(f"Split:               {args.split}")
    print(f"Iterations:          {result['iteration']}/{args.max_iterations}")
    print(f"Detector status:     {result.get('detector_status')}")
    print(f"Detector detail:     {result.get('detector_detail', 'See campaign summary')}")
    print(f"Campaign summary:    {result.get('summary_path')}")
    print(f"Status:              {result.get('status')}")
    print("\nGenerated scenarios:")
    for row in result.get("records", []):
        print(f"  {row['iteration']:02d}. {row['transformation']:<12} {Path(row['transformed_image']).name} | detections={row['detection_count']} | {row['detector_status']}")
    if result.get("detector_status") != "inference_completed":
        print("\nNOTE: Real IDD-AW images and labels were used. YOLO inference was skipped because no compatible driving checkpoint was available.")
    print("Candidate labels were copied unchanged; visually review transformed objects before using labels for quantitative metrics or retraining.")


if __name__ == "__main__":
    main()
