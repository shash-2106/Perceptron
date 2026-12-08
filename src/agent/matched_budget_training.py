"""Train matched fixed/random/adaptive discovery arms from generated cases.

The policy comparison runner owns discovery.  This module is the deliberately
separate downstream training step: every arm starts from the same checkpoint,
uses the same frozen training settings, and receives the same replay-selection
rule.  It never uses a validation or final-test split for training.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping

from src.closed_loop.domains import label_classes, label_path
from src.closed_loop.training import finetune, write_dataset


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _case_records(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    cases = []
    for index, case in enumerate(manifest.get("cases", [])):
        generated = Path(str(case.get("generated_image", ""))).expanduser().resolve()
        # Preserve the dataset's lexical path.  IDD uses symlinked images;
        # resolving them points into data/raw and breaks the sibling labels/
        # images convention used by the YOLO dataset helpers.
        source = Path(str(case.get("source_image", ""))).expanduser()
        if not generated.is_file():
            raise FileNotFoundError(f"Generated case image does not exist: {generated}")
        label = label_path(source)
        if not label.is_file():
            raise FileNotFoundError(f"Source label does not exist: {label}")
        cases.append({
            "case_id": f"{manifest['policy_name']}-{index:05d}",
            "image_path": str(generated),
            "source_image": str(source),
            "condition": case.get("transformation"),
            "seed": case.get("seed"),
        })
    if not cases:
        raise ValueError(f"No generated cases found for {manifest.get('policy_name')!r}")
    return cases


def _select_replay(
    eligible_images: list[Path],
    selected_sources: set[Path],
    target_count: int,
    seed: int,
) -> list[Path]:
    """Select deterministic class-balanced clean replay from the same pool."""
    candidates = [
        image for image in eligible_images
        if image not in selected_sources and label_path(image).is_file()
    ]
    rng = random.Random(seed)
    by_class: dict[int, list[Path]] = {}
    for image in candidates:
        for class_id in label_classes("idd", image):
            by_class.setdefault(class_id, []).append(image)
    for images in by_class.values():
        rng.shuffle(images)

    selected: list[Path] = []
    seen: set[Path] = set()
    class_order = sorted(by_class, key=lambda class_id: (len(by_class[class_id]), class_id))
    while len(selected) < target_count:
        progressed = False
        for class_id in class_order:
            while by_class[class_id]:
                image = by_class[class_id].pop()
                if image not in seen:
                    seen.add(image)
                    selected.append(image)
                    progressed = True
                    break
            if len(selected) >= target_count:
                break
        if not progressed:
            break
    return selected


def train_arm(
    *,
    arm_name: str,
    arm_result: Mapping[str, Any],
    split_path: Path,
    parent_checkpoint: Path,
    output_dir: Path,
    training: Mapping[str, Any],
    replay_ratio: float = 1.0,
    replay_images: list[Path] | None = None,
    validation_images: list[Path] | None = None,
) -> dict[str, Any]:
    """Materialize and train one arm, returning a provenance record."""
    if not parent_checkpoint.is_file():
        raise FileNotFoundError(f"Base checkpoint does not exist: {parent_checkpoint}")
    manifest_path = Path(str(arm_result["selected_case_manifest"])).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = _case_records(manifest)
    if replay_images is None:
        eligible_images = sorted(
            path for path in split_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        selected_sources = {Path(case["source_image"]) for case in cases}
        replay_count = round(len(cases) * replay_ratio)
        replay = _select_replay(eligible_images, selected_sources, replay_count, int(arm_result["seed"]))
    else:
        replay = list(replay_images)

    arm_dir = output_dir / arm_name
    dataset = write_dataset(
        "idd", arm_dir / "dataset", cases, replay,
        val_images=validation_images or [],
    )
    telemetry: dict[str, Any] = {}
    candidate = (arm_dir / "train" / "weights" / "last.pt").resolve()
    results_csv = arm_dir / "train" / "results.csv"
    completed_epochs = max(0, len(results_csv.read_text(encoding="utf-8").splitlines()) - 1) if results_csv.is_file() else 0
    if not candidate.is_file() or completed_epochs < int(training["epochs"]):
        candidate = finetune(
            parent_checkpoint,
            dataset["config"],
            arm_dir,
            epochs=int(training["epochs"]),
            batch=int(training["batch"]),
            lr0=float(training["lr0"]),
            seed=int(arm_result["seed"]),
            on_epoch=lambda _: None,
            freeze=int(training["freeze"]),
            device=str(training.get("device", "auto")),
            telemetry_out=telemetry,
        ).resolve()
    else:
        telemetry_path = arm_dir / "train_telemetry.json"
        if telemetry_path.is_file():
            telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    if candidate.name != "last.pt":
        raise ValueError(f"Expected Ultralytics last.pt, got {candidate}")

    record = {
        "arm": arm_name,
        "parent_model": "idd-base",
        "parent_checkpoint": str(parent_checkpoint.resolve()),
        "parent_sha256": sha256_file(parent_checkpoint),
        "selected_case_manifest": str(manifest_path),
        "generated_cases": len(cases),
        "replay_cases": len(replay),
        "validation_cases": len(validation_images or []),
        "dataset": dataset,
        "training": dict(training),
        "telemetry": telemetry,
        "candidate_checkpoint": str(candidate),
        "candidate_sha256": sha256_file(candidate),
    }
    (arm_dir / "training_manifest.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return record


def train_comparison_arms(
    comparison: Mapping[str, Any],
    *,
    split_path: Path,
    parent_checkpoint: Path,
    output_dir: Path,
    training: Mapping[str, Any],
    replay_ratio: float = 1.0,
) -> dict[str, Any]:
    """Train all three arms and attach checkpoint provenance to the comparison."""
    eligible_images = sorted(
        path for path in split_path.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    all_selected_sources = {
        Path(str(case.get("source_image"))).expanduser()
        for arm in comparison["arms"].values()
        for case in json.loads(Path(str(arm["selected_case_manifest"])).read_text(encoding="utf-8")).get("cases", [])
    }
    generated_counts = [int(arm["actual_scenario_count"]) for arm in comparison["arms"].values()]
    if len(set(generated_counts)) != 1:
        raise ValueError(f"Matched training requires equal generated-case counts, got {generated_counts}")
    common_replay = _select_replay(
        eligible_images,
        all_selected_sources,
        round(generated_counts[0] * replay_ratio),
        int(comparison["shared_budget"]["seed"]),
    )
    common_validation = _select_replay(
        eligible_images,
        all_selected_sources | set(common_replay),
        min(12, max(1, len(eligible_images))),
        int(comparison["shared_budget"]["seed"]) + 1,
    )

    records = {}
    for arm_name in ("fixed", "random", "adaptive"):
        records[arm_name] = train_arm(
            arm_name=arm_name,
            arm_result=comparison["arms"][arm_name],
            split_path=split_path,
            parent_checkpoint=parent_checkpoint,
            output_dir=output_dir,
            training=training,
            replay_ratio=replay_ratio,
            replay_images=common_replay,
            validation_images=common_validation,
        )
    return {"training_arms": records}
