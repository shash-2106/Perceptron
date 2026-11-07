"""Manual smoke test for the unified scenario generator."""
from __future__ import annotations
import argparse
from pathlib import Path
from src.generation.scenario_generator import generate_scenario


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["driving", "pcb"], required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--source-image")
    parser.add_argument("--transformation")
    parser.add_argument("--offline", action="store_true", help="Force OpenCV instead of Cosmos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    record = generate_scenario(
        prompt=args.prompt,
        domain=args.domain,
        source_image_path=args.source_image,
        transformation=args.transformation,
        prefer_cosmos=not args.offline,
        seed=args.seed,
    )
    print("Scenario generated and saved:")
    for key in ["scenario_id", "domain", "generation_method", "image_path", "annotation_status", "ground_truth_annotation_path"]:
        print(f"{key}: {record.get(key)}")
    print("metadata:", record.get("metadata_path"))


if __name__ == "__main__":
    main()
