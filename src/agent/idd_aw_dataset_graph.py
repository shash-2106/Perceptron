"""Dataset-backed IDD-AW stress-test campaign implemented with LangGraph.

This graph always uses real images and YOLO labels from the configured IDD-AW
validation split. If a compatible driving checkpoint is supplied, it also runs
inference. If no checkpoint is available, image transformation and artifact
creation still run, while perception is explicitly marked as skipped.

Important: copied labels are candidate labels after adverse transformations.
They must be visually reviewed before quantitative evaluation or retraining.
"""
from __future__ import annotations

import json
import random
import shutil
import uuid
from pathlib import Path
from typing import Any, TypedDict

import yaml
from langgraph.graph import END, START, StateGraph

from src.generation.fallbacks import apply_transformation
from src.perception.detector import YOLODetector

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRANSFORMATIONS = ("fog", "rain", "low_light", "motion_blur")


class IDDAWCampaignState(TypedDict, total=False):
    campaign_id: str
    image_paths: list[str]
    label_paths: dict[str, str]
    output_dir: str
    max_iterations: int
    iteration: int
    seed: int
    current_image: str
    current_label: str
    current_transform: str
    current_output_image: str
    current_output_label: str
    current_metadata: str
    current_detections: list[dict[str, Any]]
    detector_status: str
    detector_detail: str
    records: list[dict[str, Any]]
    status: str
    summary_path: str


def _resolve_dataset_paths(config_path: str | Path, split: str) -> tuple[list[Path], dict[str, Path], dict[int, str]]:
    config_file = Path(config_path).resolve()
    if not config_file.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {config_file}")
    config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'")

    root_value = Path(str(config.get("path", ".")))
    project_root = config_file.parent.parent
    dataset_root = root_value if root_value.is_absolute() else (project_root / root_value).resolve()
    split_value = config.get(split)
    if not split_value:
        raise ValueError(f"Dataset YAML does not define {split!r}")
    image_dir_value = Path(str(split_value))
    image_dir = image_dir_value if image_dir_value.is_absolute() else (dataset_root / image_dir_value).resolve()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"IDD-AW {split} image directory not found: {image_dir}")

    # YOLO convention: images/<split>/<stem>.<ext> -> labels/<split>/<stem>.txt
    parts = list(image_dir.parts)
    if "images" not in parts:
        raise ValueError(f"Expected the configured image path to contain an 'images' directory: {image_dir}")
    parts[parts.index("images")] = "labels"
    label_dir = Path(*parts)

    images = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    label_map = {image.stem: label_dir / f"{image.stem}.txt" for image in images}
    missing = [str(p) for p in label_map.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image(s) have no matching YOLO label file. First missing label: {missing[0]}"
        )
    if not images:
        raise FileNotFoundError(f"No images found in {image_dir}")

    names = config.get("names", {})
    if isinstance(names, list):
        class_names = {i: str(name) for i, name in enumerate(names)}
    else:
        class_names = {int(k): str(v) for k, v in names.items()}
    if not class_names:
        raise ValueError("No class names found in dataset YAML")
    return images, label_map, class_names


def build_idd_aw_dataset_graph(
    *,
    config_path: str | Path = "configs/domain2_idd.yaml",
    split: str = "val",
    output_dir: str | Path = "artifacts/idd_aw_campaigns",
    max_iterations: int = 10,
    seed: int = 42,
    weights_path: str | Path | None = None,
):
    """Build a runnable graph over actual IDD-AW images and labels.

    A detector is loaded only when weights_path is supplied and its class names
    exactly match configs/domain2_idd.yaml. This prevents accidentally using the
    PCB checkpoint for driving evaluation.
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    images, labels_by_stem, expected_names = _resolve_dataset_paths(config_path, split)
    rng = random.Random(seed)
    rng.shuffle(images)
    campaign_id = f"iddaw_{uuid.uuid4().hex[:10]}"
    campaign_dir = Path(output_dir) / campaign_id
    campaign_dir.mkdir(parents=True, exist_ok=True)
    image_output_dir = campaign_dir / "images"
    label_output_dir = campaign_dir / "labels_candidate"
    image_output_dir.mkdir(parents=True, exist_ok=True)
    label_output_dir.mkdir(parents=True, exist_ok=True)

    detector = None
    detector_status = "skipped_no_driving_checkpoint"
    detector_detail = "No driving checkpoint was supplied; real IDD-AW scenarios will be generated, but inference is skipped."
    if weights_path:
        weight_file = Path(weights_path)
        if weight_file.is_file():
            candidate = YOLODetector(str(weight_file))
            actual_names_raw = candidate.names
            actual_names = {int(k): str(v) for k, v in actual_names_raw.items()} if isinstance(actual_names_raw, dict) else {i: str(v) for i, v in enumerate(actual_names_raw)}
            expected_order = [expected_names[k] for k in sorted(expected_names)]
            actual_order = [actual_names[k] for k in sorted(actual_names)]
            if actual_order != expected_order:
                detector_status = "skipped_class_mapping_mismatch"
                detector_detail = (
                    f"Checkpoint class mapping {actual_order} does not match IDD-AW mapping {expected_order}. "
                    "Refusing to run this checkpoint on IDD-AW."
                )
            else:
                detector = candidate
                detector_status = "ready"
                detector_detail = f"Loaded compatible checkpoint: {weight_file}"
        else:
            detector_status = "skipped_checkpoint_not_found"
            detector_detail = f"Checkpoint path does not exist: {weight_file}"

    def select_scenario(state: IDDAWCampaignState) -> dict[str, Any]:
        index = state.get("iteration", 0)
        image_path = images[index % len(images)]
        label_path = labels_by_stem[image_path.stem]
        transform = TRANSFORMATIONS[index % len(TRANSFORMATIONS)]
        return {
            "current_image": str(image_path),
            "current_label": str(label_path),
            "current_transform": transform,
        }

    def transform_scenario(state: IDDAWCampaignState) -> dict[str, Any]:
        index = state["iteration"] + 1
        source = Path(state["current_image"])
        label = Path(state["current_label"])
        transform = state["current_transform"]
        output_image = image_output_dir / f"iter_{index:02d}_{source.stem}_{transform}{source.suffix.lower()}"
        output_label = label_output_dir / f"iter_{index:02d}_{source.stem}_{transform}.txt"
        apply_transformation(source, output_image, transform)
        shutil.copy2(label, output_label)

        metadata = {
            "campaign_id": campaign_id,
            "iteration": index,
            "domain": "driving",
            "dataset": "IDD-AW",
            "source_split": split,
            "source_image": str(source),
            "source_label": str(label),
            "transformed_image": str(output_image),
            "candidate_label": str(output_label),
            "transformation": transform,
            "annotation_status": "inherited_needs_visual_review",
            "label_note": "Image-space transformation preserves coordinates, but visibility may change; review before quantitative scoring or retraining.",
        }
        metadata_path = output_image.with_suffix(".json")
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return {
            "current_output_image": str(output_image),
            "current_output_label": str(output_label),
            "current_metadata": str(metadata_path),
        }

    def run_perception(state: IDDAWCampaignState) -> dict[str, Any]:
        if detector is None:
            return {"current_detections": [], "detector_status": detector_status, "detector_detail": detector_detail}
        detections = detector.predict(state["current_output_image"])
        return {"current_detections": detections, "detector_status": "inference_completed", "detector_detail": detector_detail}

    def record_iteration(state: IDDAWCampaignState) -> dict[str, Any]:
        record = {
            "iteration": state["iteration"] + 1,
            "source_image": state["current_image"],
            "source_label": state["current_label"],
            "transformed_image": state["current_output_image"],
            "candidate_label": state["current_output_label"],
            "metadata": state["current_metadata"],
            "transformation": state["current_transform"],
            "detector_status": state.get("detector_status", detector_status),
            "detection_count": len(state.get("current_detections", [])),
            "detections": state.get("current_detections", []),
        }
        records = list(state.get("records", [])) + [record]
        next_iteration = state["iteration"] + 1
        summary_path = campaign_dir / "campaign_summary.json"
        summary = {
            "campaign_id": campaign_id,
            "domain": "driving",
            "objective": "Improve robustness under adverse conditions",
            "split": split,
            "max_iterations": max_iterations,
            "completed_iterations": next_iteration,
            "detector_status": state.get("detector_status", detector_status),
            "detector_detail": state.get("detector_detail", detector_detail),
            "records": records,
            "metrics_status": "not_computed" if detector is None else "inference_only_candidate_labels_not_scored",
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return {"records": records, "iteration": next_iteration, "summary_path": str(summary_path), "status": "running" if next_iteration < max_iterations else "completed"}

    workflow = StateGraph(IDDAWCampaignState)
    workflow.add_node("select_scenario", select_scenario)
    workflow.add_node("transform_scenario", transform_scenario)
    workflow.add_node("run_perception", run_perception)
    workflow.add_node("record_iteration", record_iteration)
    workflow.add_edge(START, "select_scenario")
    workflow.add_edge("select_scenario", "transform_scenario")
    workflow.add_edge("transform_scenario", "run_perception")
    workflow.add_edge("run_perception", "record_iteration")
    workflow.add_conditional_edges(
        "record_iteration",
        lambda state: "select_scenario" if state["iteration"] < max_iterations else END,
    )
    graph = workflow.compile()

    initial_state: IDDAWCampaignState = {
        "campaign_id": campaign_id,
        "image_paths": [str(p) for p in images],
        "output_dir": str(campaign_dir),
        "max_iterations": max_iterations,
        "iteration": 0,
        "seed": seed,
        "records": [],
        "detector_status": detector_status,
        "status": "running",
    }
    return graph, initial_state
