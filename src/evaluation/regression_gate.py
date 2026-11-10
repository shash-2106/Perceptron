
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_TOLERANCES = {
    "precision": 0.01,
    "recall": 0.01,
    "map50": 0.01,
    "map50_95": 0.01,
}

_METRIC_ALIASES = {
    "map50": ("map50", "mAP50"),
    "map50_95": ("map50_95", "mAP50_95"),
}


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_experiment_compatibility(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> list[str]:

    errors = []

    baseline_exp = baseline["experiment"]
    candidate_exp = candidate["experiment"]

    baseline_artifacts = baseline["artifacts"]
    candidate_artifacts = candidate["artifacts"]

    baseline_eval = baseline["evaluation"]
    candidate_eval = candidate["evaluation"]

    if baseline_exp.get("domain") != candidate_exp.get("domain"):
        errors.append("Domain mismatch.")

    if baseline_exp.get("split") != candidate_exp.get("split"):
        errors.append("Evaluation split mismatch.")

    if (
        baseline_artifacts.get("data_config_sha256")
        != candidate_artifacts.get("data_config_sha256")
    ):
        errors.append("Dataset configuration mismatch.")

    if baseline_eval != candidate_eval:
        errors.append("Evaluation settings mismatch.")

    return errors


def evaluate_regression(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    tolerances: dict[str, float] | None = None,
) -> dict[str, Any]:

    tolerances = tolerances or DEFAULT_TOLERANCES

    compatibility_errors = validate_experiment_compatibility(
        baseline,
        candidate,
    )

    if compatibility_errors:
        return {
            "status": "INVALID",
            "passed": False,
            "errors": compatibility_errors,
            "metrics": {},
        }

    baseline_metrics = baseline["metrics"]["overall"]
    candidate_metrics = candidate["metrics"]["overall"]

    metric_results = {}
    failures = []

    for metric, max_drop in tolerances.items():
        aliases = _METRIC_ALIASES.get(metric, (metric,))
        baseline_value = next(
            (baseline_metrics[name] for name in aliases if name in baseline_metrics),
            None,
        )
        candidate_value = next(
            (candidate_metrics[name] for name in aliases if name in candidate_metrics),
            None,
        )

        if baseline_value is None or candidate_value is None:
            metric_results[metric] = {
                "status": "MISSING",
                "baseline": baseline_value,
                "candidate": candidate_value,
            }
            failures.append(f"{metric}: missing metric value.")
            continue

        delta = candidate_value - baseline_value
        passed = delta >= -max_drop

        metric_results[metric] = {
            "baseline": baseline_value,
            "candidate": candidate_value,
            "delta": delta,
            "allowed_drop": max_drop,
            "status": "PASS" if passed else "FAIL",
        }

        if not passed:
            failures.append(
                f"{metric}: regression of {abs(delta):.4f} "
                f"exceeds tolerance of {max_drop:.4f}."
            )

    return {
        "status": "PASS" if not failures else "FAIL",
        "passed": not failures,
        "errors": failures,
        "metrics": metric_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check candidate model for validation regressions."
    )

    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument("--precision-drop", type=float, default=0.01)
    parser.add_argument("--recall-drop", type=float, default=0.01)
    parser.add_argument("--map50-drop", type=float, default=0.01)
    parser.add_argument("--map50-95-drop", type=float, default=0.01)

    args = parser.parse_args()

    tolerances = {
        "precision": args.precision_drop,
        "recall": args.recall_drop,
        "map50": args.map50_drop,
        "map50_95": args.map50_95_drop,
    }

    if any(value < 0 for value in tolerances.values()):
        parser.error("Regression tolerances cannot be negative.")

    baseline = load_json(args.baseline)
    candidate = load_json(args.candidate)

    result = evaluate_regression(
        baseline,
        candidate,
        tolerances,
    )

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print(json.dumps(result, indent=4))
    print(f"\nRegression gate: {result['status']}")
    print(f"Report saved to: {output}")

    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
