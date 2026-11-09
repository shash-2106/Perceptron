
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRICS = (
    "precision",
    "recall",
    "map50",
    "map50_95",
)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_delta(
    baseline: float | None,
    candidate: float | None,
) -> dict[str, float | None]:

    if baseline is None or candidate is None:
        return {
            "baseline": baseline,
            "candidate": candidate,
            "delta": None,
            "relative_change_percent": None,
        }

    delta = candidate - baseline

    relative_change = (
        (delta / abs(baseline)) * 100
        if baseline != 0
        else None
    )

    return {
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
        "relative_change_percent": relative_change,
    }


def compare_metric_groups(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:

    comparison = {}

    for metric in METRICS:
        comparison[metric] = calculate_delta(
            baseline.get(metric),
            candidate.get(metric),
        )

    return comparison


def compare_models(
    baseline_path: str | Path,
    candidate_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:

    baseline_data = load_json(baseline_path)
    candidate_data = load_json(candidate_path)

    baseline_metrics = baseline_data["metrics"]
    candidate_metrics = candidate_data["metrics"]

    # Overall comparison
    overall = compare_metric_groups(
        baseline_metrics["overall"],
        candidate_metrics["overall"],
    )

    # Per-class comparison
    baseline_classes = baseline_metrics.get("per_class", {})
    candidate_classes = candidate_metrics.get("per_class", {})

    per_class = {}

    all_classes = sorted(
        set(baseline_classes) | set(candidate_classes),
        key=str,
    )

    for class_id in all_classes:
        baseline_class = baseline_classes.get(class_id)
        candidate_class = candidate_classes.get(class_id)

        if baseline_class is None or candidate_class is None:
            per_class[class_id] = {
                "status": "missing_from_one_model",
                "baseline": baseline_class,
                "candidate": candidate_class,
            }
            continue

        per_class[class_id] = {
            "class_name": baseline_class.get(
                "class_name",
                candidate_class.get("class_name"),
            ),
            "metrics": compare_metric_groups(
                baseline_class,
                candidate_class,
            ),
        }

    result = {
        "comparison": {
            "baseline": baseline_data["experiment"]["name"],
            "candidate": candidate_data["experiment"]["name"],
        },
        "overall": overall,
        "per_class": per_class,
    }

    if output_path:
        output = Path(output_path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        with output.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline and candidate model benchmarks."
    )

    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    result = compare_models(
        baseline_path=args.baseline,
        candidate_path=args.candidate,
        output_path=args.output,
    )

    print(json.dumps(result["overall"], indent=4))
    print(f"\nComparison saved to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
