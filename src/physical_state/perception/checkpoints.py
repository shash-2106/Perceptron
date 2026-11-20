"""Checkpoint save/load. A checkpoint carries everything needed to rebuild and trust a model."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.physical_state.core.config import ModelConfig
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.core.schemas import utc_now
from src.physical_state.core.seeding import sha256_bytes
from src.physical_state.perception.state_estimator import StateEstimator

CHECKPOINT_FORMAT = 1


def save_checkpoint(path: Path, model: StateEstimator, *, variant: str, context_features: list[str],
                    environments: list[str], calibration: dict[str, float], training: dict[str, Any]) -> str:
    """Write atomically and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "state_dict": model.state_dict(),
        "model_config": model.config.model_dump(mode="json"),
        "context_dim": model.context_dim,
        "variant": variant,
        "context_features": context_features,
        "environments": environments,
        "calibration": calibration,
        "training": training,
        "created_at": utc_now(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return file_sha256(path)


def file_sha256(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def load_checkpoint(path: str | Path, *, expected_sha256: str | None = None) -> tuple[StateEstimator, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise PerceptronError(f"Checkpoint not found: {path}")
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise PerceptronError(f"Checkpoint {path} does not match its registered SHA-256 (modified or corrupted)")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise PerceptronError(f"Unsupported checkpoint format in {path}")
    model = StateEstimator(ModelConfig.model_validate(payload["model_config"]), payload["context_dim"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    metadata = {key: value for key, value in payload.items() if key != "state_dict"}
    return model, metadata
