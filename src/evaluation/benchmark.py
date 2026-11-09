
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import ultralytics
import yaml

from src.perception.metrics import evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_dataset_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def run_benchmark(
    weights_path: str | Path,
    data_yaml: str | Path,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 16,
    device: str | None = None,
    output_path: str | Path | None = None,
    experiment_name: str = "benchmark",
) -> dict[str, Any]:

    weights = Path(weights_path).resolve()
    config = Path(data_yaml).resolve()

    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")

    if not config.is_file():
        raise FileNotFoundError(f"Dataset config not found: {config}")

    dataset_config = load_dataset_config(config)

    # Reuse the existing evaluation implementation.
    metrics = evaluate_model(
        weights_path=weights,
        data_yaml=config,
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
    )

    result = {
        "experiment": {
            "name": experiment_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "domain": config.stem,
            "split": split,
        },
        "artifacts": {
            "weights": str(weights),
            "weights_sha256": sha256_file(weights),
            "data_config": str(config),
            "data_config_sha256": sha256_file(config),
            "dataset_root": dataset_config.get("path"),
        },
        "evaluation": {
            "imgsz": imgsz,
            "batch": batch,
            "device": device or "auto",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "metrics": metrics,
    }

    if output_path:
        output = Path(output_path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        with output.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a YOLO checkpoint and record benchmark results."
    )

    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--name", default="benchmark")

    args = parser.parse_args()

    result = run_benchmark(
        weights_path=args.weights,
        data_yaml=args.config,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        output_path=args.output,
        experiment_name=args.name,
    )

    print(json.dumps(result["metrics"], indent=4))
    print(f"\nBenchmark saved to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
