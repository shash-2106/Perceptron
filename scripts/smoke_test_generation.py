"""Dataset-free smoke test for the OpenCV scenario-generation pipeline.

The generated fixture is synthetic and is ONLY for checking that the code
runs. It is not IDD-AW data and must never be used for detector evaluation or
training.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.generation.scenario_generator import generate_scenario
from src.generation.scenario_repository import ScenarioRepository


def make_fixture(path: Path, width: int = 640, height: int = 384) -> None:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (125, 150, 170)  # sky/background
    cv2.rectangle(image, (0, height // 2), (width, height), (65, 65, 65), -1)
    road = np.array([[width * 0.36, height * 0.50], [width * 0.64, height * 0.50],
                     [width, height], [0, height]], dtype=np.int32)
    cv2.fillPoly(image, [road], (75, 75, 75))
    cv2.line(image, (width // 2, height // 2 + 25), (width // 2, height - 10), (220, 220, 220), 4)
    cv2.rectangle(image, (90, 220), (155, 295), (30, 90, 180), -1)
    cv2.circle(image, (420, 245), 18, (30, 30, 220), -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write fixture image: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformation", choices=["fog", "rain", "low_light", "blur", "brightness", "contrast", "snow", "motion_blur"], default="fog")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fixture = Path("artifacts/dev_fixtures/not_dataset_sample.jpg")
    make_fixture(fixture)
    record = generate_scenario(
        prompt=f"Development-only test image with {args.transformation}",
        domain="driving",
        source_image_path=fixture,
        transformation=args.transformation,
        prefer_cosmos=False,
        seed=args.seed,
        repository=ScenarioRepository("artifacts/smoke_test_scenarios"),
    )
    print("SMOKE TEST PASSED")
    print("This is a synthetic code-test fixture, NOT an IDD-AW sample.")
    print("Generation method:", record["generation_method"])
    print("Image:", Path(record["image_path"]).resolve())
    print("Metadata:", Path(record["metadata_path"]).resolve())
    print("Annotation status:", record["annotation_status"])


if __name__ == "__main__":
    main()
