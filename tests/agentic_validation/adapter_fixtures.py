"""Reusable private fixtures for driving and PCB adapter unit tests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


DRIVING_CLASS_NAMES = {
    0: "car",
    1: "motorcycle",
    2: "rider",
    3: "person",
    4: "bus",
    5: "truck",
    6: "auto_rickshaw",
}
PCB_CLASS_NAMES = {
    0: "Open",
    1: "Short",
    2: "Mousebite",
    3: "Spur",
    4: "Missing-hole",
    5: "Copper",
}


class NormalizedMockDetector:
    def __init__(self, names: dict[int, str]) -> None:
        self.names = names

    def predict(self, path: str) -> list[dict[str, Any]]:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        height, width = image.shape[:2]
        return [{
            "class_id": 0,
            "class_name": self.names[0],
            "confidence": 0.875,
            "bbox_xyxy": [width * .25, height * .25, width * .75, height * .75],
            "bbox_normalized": [.5, .5, .5, .5],
        }]


def make_yolo_fixture(
    tmp_path: Path,
    name: str,
    class_names: dict[int, str],
) -> tuple[Path, Path, Path, Path]:
    root = tmp_path / f"{name}_dataset"
    image_dir = root / "images" / "val"
    label_dir = root / "labels" / "val"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    source = image_dir / "source.png"
    generated = tmp_path / "generated.png"
    image = np.full((32, 48, 3), 110, dtype=np.uint8)
    assert cv2.imwrite(str(source), image)
    assert cv2.imwrite(str(generated), image)
    (label_dir / "source.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "path": str(root),
            "val": "images/val",
            "train": "images/val",
            "names": class_names,
        }),
        encoding="utf-8",
    )
    checkpoint = tmp_path / f"{name}.pt"
    checkpoint.write_bytes(b"synthetic test checkpoint")
    return config_path, checkpoint, source, generated
