"""Controlled retraining: fine-tune the parent YOLO checkpoint on approved hard cases + clean replay."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

import yaml

from src.closed_loop.domains import PROJECT_ROOT, get_domain, label_path


def write_dataset(domain: str, dataset_dir: Path, hard_cases: list[dict], replay: list[Path]) -> dict:
    """YOLO dataset: stressed hard-case images reuse their source's (pixel-aligned) labels."""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    images, labels = dataset_dir / "images" / "train", dataset_dir / "labels" / "train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for case in hard_cases:
        image = PROJECT_ROOT / case["image_path"]
        name = f"hc_{case['case_id']}{image.suffix}"
        shutil.copy2(image, images / name)
        shutil.copy2(label_path(PROJECT_ROOT / case["source_image"]), labels / f"hc_{case['case_id']}.txt")
    for source in replay:
        shutil.copy2(source, images / f"replay_{source.name}")
        shutil.copy2(label_path(source), labels / f"replay_{source.stem}.txt")
    config = dataset_dir / "data.yaml"
    config.write_text(yaml.safe_dump({"path": str(dataset_dir), "train": "images/train", "val": "images/train",
                                      "names": get_domain(domain).class_names}, sort_keys=False), encoding="utf-8")
    return {"config": config, "hard_cases": len(hard_cases), "replay": len(replay),
            "total": len(hard_cases) + len(replay)}


def finetune(parent_checkpoint: Path, data_config: Path, out_dir: Path, *, epochs: int, batch: int, lr0: float,
             seed: int, on_epoch: Callable[[dict], None], freeze: int = 0) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(parent_checkpoint))

    def epoch_end(trainer) -> None:
        losses = trainer.label_loss_items(trainer.tloss, prefix="train") if trainer.tloss is not None else {}
        on_epoch({"epoch": int(trainer.epoch) + 1, "epochs": int(trainer.epochs),
                  "losses": {k.replace("train/", ""): round(float(v), 4) for k, v in losses.items()}})

    model.add_callback("on_train_epoch_end", epoch_end)
    # nbs=batch: Ultralytics otherwise accumulates gradients up to a nominal batch of 64 images before each
    # optimizer step, so a ~100-image fine-tune got only a handful of updates and the weights barely moved.
    # freeze: keep the first `freeze` layers (backbone) fixed so clean-data performance is protected.
    model.train(data=str(data_config), epochs=epochs, imgsz=640, batch=batch, nbs=batch, device="cpu", workers=0,
                val=False, plots=False, project=str(out_dir), name="train", exist_ok=True, amp=False,
                optimizer="SGD", lr0=lr0, lrf=0.1, momentum=0.9, warmup_epochs=1, mosaic=0.0, close_mosaic=0,
                freeze=freeze or None, seed=seed, deterministic=True, verbose=True)
    weights = out_dir / "train" / "weights" / "last.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Training finished without producing {weights}")
    return weights
