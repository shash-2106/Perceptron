"""Controlled retraining: fine-tune the parent YOLO checkpoint on approved hard cases + clean replay."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Callable

import yaml

from src.closed_loop.domains import PROJECT_ROOT, get_domain, label_classes, label_path, source_group
from src.closed_loop.hardware import clear_device_cache, is_oom_error, peak_memory_mb, resolve_device


def assess_dataset_readiness(
    domain: str,
    cases: list[dict],
    replay: list[Path],
    reserved_rel: set[str],
    heldout_sha: set[str],
    *,
    min_unique_sequences: int = 1,
    warn_unique_sequences: int = 1,
    max_empty_fraction: float = 0.25,
) -> dict:
    """Pre-training data-readiness gate distinguishing fatal integrity errors from coverage warnings."""
    fatal_errors: list[str] = []
    warnings: list[str] = []

    if not cases:
        fatal_errors.append("no approved hard cases in training dataset")
    if not cases and not replay:
        fatal_errors.append("training dataset is empty")

    for c in cases:
        if not (PROJECT_ROOT / c["image_path"]).is_file():
            fatal_errors.append(f"missing hard-case image: {c['image_path']}")
            break
        if not label_path(PROJECT_ROOT / c["source_image"]).is_file():
            fatal_errors.append(f"missing hard-case label for: {c['source_image']}")
            break
    for p in replay:
        if not p.is_file() or not label_path(p).is_file():
            fatal_errors.append(f"missing replay image or label: {p.name}")
            break

    sources = {c["source_image"] for c in cases} | {
        (p.relative_to(PROJECT_ROOT).as_posix() if p.is_relative_to(PROJECT_ROOT) else p.as_posix())
        for p in replay
    }
    overlap = sorted(sources & reserved_rel)
    sha_overlap = sorted({c["sha256"] for c in cases} & heldout_sha)
    if overlap or sha_overlap:
        fatal_errors.append(
            f"leakage check failed: {len(overlap)} sources / {len(sha_overlap)} image hashes overlap reserved evaluation"
        )

    hc_seqs = {source_group(domain, PROJECT_ROOT / c["source_image"]) for c in cases}
    rep_seqs = {source_group(domain, p) for p in replay}
    all_seqs = hc_seqs | rep_seqs

    if len(hc_seqs) < min_unique_sequences:
        warnings.append(f"low hard-case sequence diversity: {len(hc_seqs)} < {min_unique_sequences}")
    elif len(hc_seqs) < warn_unique_sequences:
        warnings.append(f"moderate hard-case sequence diversity: {len(hc_seqs)} < {warn_unique_sequences}")

    empty_replay = sum(1 for p in replay if not label_classes(domain, p))
    total = len(cases) + len(replay)
    empty_frac = empty_replay / total if total else 0.0
    if empty_frac > max_empty_fraction:
        warnings.append(f"high empty-label replay fraction: {empty_frac:.2f} > {max_empty_fraction:.2f}")

    status = "FAIL" if fatal_errors else ("WARN" if warnings else "PASS")
    return {
        "status": status,
        "fatal_errors": fatal_errors,
        "warnings": warnings,
        "unique_hc_sequences": len(hc_seqs),
        "unique_replay_sequences": len(rep_seqs),
        "unique_total_sequences": len(all_seqs),
        "empty_replay": empty_replay,
        "total_images": total,
    }


def write_dataset(domain: str, dataset_dir: Path, hard_cases: list[dict], replay: list[Path],
                  val_images: list[Path] | None = None) -> dict:
    """YOLO dataset: stressed hard-case images reuse their source's (pixel-aligned) labels.

    Never aliases ``val`` to ``images/train`` so training-set metrics cannot be mistaken for
    independent validation.
    """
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

    val_dir = dataset_dir / "images" / "val"
    val_lbl_dir = dataset_dir / "labels" / "val"
    val_dir.mkdir(parents=True)
    val_lbl_dir.mkdir(parents=True)
    for source in (val_images or ()):
        shutil.copy2(source, val_dir / f"val_{source.name}")
        shutil.copy2(label_path(source), val_lbl_dir / f"val_{source.stem}.txt")

    config = dataset_dir / "data.yaml"
    data_cfg = {
        "path": str(dataset_dir),
        "train": "images/train",
        "val": "images/val",
        "names": get_domain(domain).class_names,
    }
    config.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    return {"config": config, "hard_cases": len(hard_cases), "replay": len(replay),
            "val_images": len(val_images or ()), "total": len(hard_cases) + len(replay)}


def finetune(parent_checkpoint: Path, data_config: Path, out_dir: Path, *, epochs: int, batch: int, lr0: float,
             seed: int, on_epoch: Callable[[dict], None], freeze: int = 0, device: str | None = None,
             allow_oom_recovery: bool = True, min_batch: int = 1,
             telemetry_out: dict | None = None) -> Path:
    from ultralytics import YOLO

    resolved = resolve_device(device)
    target_device = resolved["device"]
    safe_cap = resolved["hardware"]["safe_batch_cap"]
    current_batch = max(1, int(batch))
    adjustments: list[dict] = []
    if current_batch > safe_cap and resolved["hardware"]["unified_memory"]:
        adjustments.append({
            "reason": "unified_memory_cap",
            "from_batch": current_batch,
            "to_batch": safe_cap,
            "total_ram_gb": resolved["hardware"]["total_ram_gb"],
        })
        current_batch = safe_cap

    start_time = time.perf_counter()
    optimizer_steps = 0
    weights: Path | None = None

    while True:
        model = YOLO(str(parent_checkpoint))
        step_counter = [0]

        def epoch_end(trainer) -> None:
            losses = trainer.label_loss_items(trainer.tloss, prefix="train") if trainer.tloss is not None else {}
            on_epoch({"epoch": int(trainer.epoch) + 1, "epochs": int(trainer.epochs),
                      "losses": {k.replace("train/", ""): round(float(v), 4) for k, v in losses.items()}})

        def batch_end(_trainer) -> None:
            step_counter[0] += 1

        model.add_callback("on_train_epoch_end", epoch_end)
        model.add_callback("on_train_batch_end", batch_end)

        try:
            # nbs=current_batch: Ultralytics otherwise accumulates gradients up to a nominal batch of 64 images
            # before each optimizer step, so a ~100-image fine-tune got only a handful of updates.
            # freeze: keep the first `freeze` layers (backbone) fixed so clean-data performance is protected.
            model.train(data=str(data_config), epochs=epochs, imgsz=640, batch=current_batch, nbs=current_batch,
                        device=target_device, workers=0, val=False, plots=False, project=str(out_dir), name="train",
                        exist_ok=True, amp=False, optimizer="SGD", lr0=lr0, lrf=0.1, momentum=0.9,
                        warmup_epochs=1, mosaic=0.0, close_mosaic=0, freeze=freeze or None, seed=seed,
                        deterministic=True, verbose=True)
            optimizer_steps = step_counter[0]
            weights = out_dir / "train" / "weights" / "last.pt"
            break
        except Exception as exc:
            if allow_oom_recovery and is_oom_error(exc) and current_batch > min_batch:
                next_batch = max(min_batch, current_batch // 2)
                adjustments.append({
                    "reason": "oom_recovery",
                    "from_batch": current_batch,
                    "to_batch": next_batch,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                current_batch = next_batch
                clear_device_cache(target_device)
                continue
            raise

    if weights is None or not weights.is_file():
        raise FileNotFoundError(f"Training finished without producing {weights}")

    telemetry = {
        "requested_device": resolved["requested"],
        "device": target_device,
        "device_override": resolved["override"],
        "device_reason": resolved["reason"],
        "requested_batch": int(batch),
        "actual_batch": current_batch,
        "nbs": current_batch,
        "optimizer": "SGD",
        "lr0": lr0,
        "lrf": 0.1,
        "momentum": 0.9,
        "warmup_epochs": 1,
        "freeze": freeze,
        "epochs": epochs,
        "optimizer_steps": optimizer_steps,
        "runtime_seconds": round(time.perf_counter() - start_time, 3),
        "peak_memory_mb": peak_memory_mb(target_device),
        "adjustments": adjustments,
    }
    (out_dir / "train_telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    if telemetry_out is not None:
        telemetry_out.update(telemetry)
    return weights
