"""Unified Cosmos-first / OpenCV-fallback scenario generation interface."""
from __future__ import annotations

import os
import random
import uuid
from pathlib import Path
from typing import Any

import cv2

from src.generation.cosmos_client import CosmosClient, CosmosError
from src.generation.fallbacks import apply_transformation, infer_transformation
from src.generation.prompts import build_prompt
from src.generation.scenario_repository import ScenarioRepository


DOMAIN_CONFIGS = {
    "driving": Path("configs/domain2_idd.yaml"),
    "pcb": Path("configs/domain1_pcb.yaml"),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def _project_root() -> Path:
    """Return the repository root, independent of the current working directory."""
    return Path(__file__).resolve().parents[2]


class ScenarioGenerationError(RuntimeError):
    pass


def _normalise_domain(domain: str) -> str:
    value = domain.lower().strip()
    if value in {"driving", "idd", "idd_aw", "autonomous_driving"}:
        return "driving"
    if value in {"pcb", "industrial_pcb", "deeppcb"}:
        return "pcb"
    raise ValueError("domain must be 'driving' or 'pcb'")



def _find_source_image(
    domain: str,
    source_image_path: str | Path | None,
    seed: int | None,
) -> Path:
    if source_image_path:
        path = Path(source_image_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    project_root = _project_root()
    config_path = DOMAIN_CONFIGS[domain]

    if not config_path.is_absolute():
        config_path = project_root / config_path

    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    dataset_root = Path(config["path"])
    if not dataset_root.is_absolute():
        dataset_root = project_root / dataset_root

    train_split = Path(config["train"])
    image_root = (
        train_split
        if train_split.is_absolute()
        else dataset_root / train_split
    )

    candidates = (
        [
            path
            for path in image_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        if image_root.is_dir()
        else []
    )

    if not candidates:
        raise ScenarioGenerationError(
            f"No source images found in {image_root}. "
            "Provide source_image_path or configure the dataset."
        )

    return random.Random(seed).choice(candidates).resolve()


def _find_yolo_annotation(image_path: Path) -> Path | None:
    """Resolve a conventional YOLO labels/<split>/<stem>.txt sibling, if present."""
    parts = list(image_path.parts)
    try:
        image_index = parts.index("images")
        parts[image_index] = "labels"
        candidate = Path(*parts).with_suffix(".txt")
        return candidate if candidate.exists() else None
    except ValueError:
        return None


def generate_scenario(
    prompt: str,
    domain: str,
    *,
    source_image_path: str | Path | None = None,
    transformation: str | None = None,
    prefer_cosmos: bool = False,
    seed: int | None = None,
    repository: ScenarioRepository | None = None,
    cosmos_client: CosmosClient | None = None,
) -> dict[str, Any]:
    """Generate one scenario and persist its image plus metadata.

    Cosmos text-to-image outputs are marked unannotated. OpenCV outputs inherit
    source annotations only as candidates requiring human/teammate review.
    """
    domain_key = _normalise_domain(domain)
    positive_prompt, negative_prompt = build_prompt(domain_key, prompt)
    repo = repository or ScenarioRepository()
    client = cosmos_client or CosmosClient()
    scenario_id = f"scn_{uuid.uuid4().hex[:12]}"
    temp_dir = Path("artifacts/.scenario_tmp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{scenario_id}.jpg"
    generation_method = ""
    generation_metadata: dict[str, Any] = {}
    source_path: Path | None = None
    effect: str | None = None

    cosmos_enabled = os.getenv("COSMOS_ENABLED", "false").lower() in ("true", "1", "yes")
    if prefer_cosmos and cosmos_enabled and client.configured:
        try:
            generation_metadata = client.generate_image(
                positive_prompt, temp_path, negative_prompt=negative_prompt, seed=seed
            )
            generation_method = "nvidia_cosmos_text2image"
            annotation_status = "unannotated"
        except CosmosError as exc:
            generation_metadata = {"cosmos_error": str(exc), "fallback_reason": "cosmos_request_failed"}
        else:
            source_path = None
    else:
        generation_metadata = {"fallback_reason": "cosmos_not_configured_or_disabled"}

    if not generation_method:
        source_path = _find_source_image(domain_key, source_image_path, seed)
        effect = transformation or infer_transformation(prompt)
        apply_transformation(source_path, temp_path, effect)
        generation_method = "opencv_transform"
        # Geometric coordinates remain unchanged, but visibility/occlusion can
        # affect label validity. Never mark these labels verified automatically.
        source_annotation = _find_yolo_annotation(source_path)
        annotation_status = "inherited_needs_review" if source_annotation else "unannotated"
    else:
        source_annotation = None

    image = cv2.imread(str(temp_path))
    if image is None or image.size == 0:
        raise ScenarioGenerationError(f"Generated scenario image is invalid: {temp_path}")

    
    record = repo.save(
        temp_path,
        {
            "scenario_id": scenario_id,
            "domain": domain_key,
            "generation_method": generation_method,
            "prompt": positive_prompt,
            "user_prompt": prompt,
            "environmental_condition": effect or prompt,
            "source_image_path": str(source_path) if source_path else None,
            "annotation_status": annotation_status,

            # Inherited annotations are candidates, not verified ground truth.
            "ground_truth_annotation_path": None,

            "seed": seed,
            "generation_metadata": generation_metadata,
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
        },
        annotation_path=source_annotation,
    )

    temp_path.unlink(missing_ok=True)
    return record
