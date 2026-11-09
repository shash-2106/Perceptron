"""Check expected IDD-AW processed-data and driving-checkpoint locations."""
from __future__ import annotations

from pathlib import Path
import yaml


def main() -> None:
    root = Path.cwd()
    config_path = root / "configs" / "domain2_idd.yaml"
    if not config_path.is_file():
        raise SystemExit(f"Run this from the repository root; missing {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_root = Path(config["path"])
    if not dataset_root.is_absolute():
        dataset_root = root / dataset_root

    print("IDD-AW processed dataset check")
    total = 0
    for split_key in ("train", "val"):
        split = Path(config[split_key])
        image_dir = split if split.is_absolute() else dataset_root / split
        label_dir = dataset_root / "labels" / split.name
        images = [p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}] if image_dir.is_dir() else []
        labels = list(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        total += len(images)
        print(f"{split_key:5} images: {len(images):5} | labels: {len(labels):5}")
        print(f"      image dir: {image_dir}")
        print(f"      label dir: {label_dir}")

    print("Total processed images:", total)
    print("\nDriving checkpoint candidates:")
    candidates = [
        root / "runs/detect/experiments/driving/baseline_run/weights/best.pt",
        root / "experiments/domain2_driving/best.pt",
    ]
    found = False
    for candidate in candidates:
        print(("FOUND " if candidate.is_file() else "MISSING ") + str(candidate))
        found = found or candidate.is_file()
    if not found:
        print("No driving checkpoint found at the documented locations. Do not substitute the PCB checkpoint.")

    if total == 0:
        print("\nIDD-AW processed images are not ready. Download/extract the official IDD-AW archive and run the converter first.")


if __name__ == "__main__":
    main()
