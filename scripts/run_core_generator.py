"""Run a standalone procedural stress-generation campaign."""
from __future__ import annotations

import argparse

from src.generation.core_generator import CampaignConfig, CoreGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        "--dataset-config",
        dest="dataset_config",
        default="configs/domain2_idd.yaml",
        help="Dataset YAML configuration",
    )
    parser.add_argument("--dataset-split", default="train", help="Dataset split key (default: train)")
    parser.add_argument("--domain", choices=("driving", "pcb"), default="driving")
    parser.add_argument(
        "--objective",
        choices=("improve_robustness", "discover_failures"),
        default="improve_robustness",
    )
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--images-per-iteration", type=int, default=1)
    parser.add_argument("--transforms", nargs="+", help="Transformations to apply")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--severity", type=float, default=0.5)
    parser.add_argument("--output-dir", default="artifacts/campaigns")
    parser.add_argument("--campaign-id")
    args = parser.parse_args()

    config_options = {
        "domain": args.domain,
        "objective": args.objective,
        "max_iterations": args.max_iterations,
        "dataset_config": args.dataset_config,
        "dataset_split": args.dataset_split,
        "images_per_iteration": args.images_per_iteration,
        "seed": args.seed,
        "severity": args.severity,
        "output_dir": args.output_dir,
    }
    if args.transforms:
        config_options["transformations"] = args.transforms
    if args.campaign_id:
        config_options["campaign_id"] = args.campaign_id
    config = CampaignConfig(**config_options)
    generator = CoreGenerator(config)

    print(f"Campaign ID: {config.campaign_id}")
    for iteration in range(1, config.max_iterations + 1):
        if iteration in generator.completed_iterations:
            print(f"Iteration {iteration}: already recorded; skipping")
            continue
        print(f"Current iteration: {iteration}")
        result = generator.generate_iteration(
            iteration,
            progress_callback=lambda transformation: print(
                f"Transformation being applied: {transformation}"
            ),
        )
        print(f"Images generated: {result.successful_images}")
        print(f"Failures: {result.failures}")

    print(f"Final artifact location: {generator.campaign_dir}")


if __name__ == "__main__":
    main()
