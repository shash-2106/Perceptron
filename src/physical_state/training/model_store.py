"""Creating, registering and loading model versions.

Every model version is a checkpoint file plus a ``model_versions`` row that
stores its SHA-256. Loading verifies the hash, so a silently replaced file is
detected. Old checkpoints are never deleted.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.core.logging_setup import get_logger
from src.physical_state.core.schemas import Split
from src.physical_state.perception.checkpoints import save_checkpoint
from src.physical_state.perception.inference import Predictor
from src.physical_state.perception.state_estimator import StateEstimator, variant_config
from src.physical_state.storage.database import PerceptronDatabase
from src.physical_state.training.dataset import SequenceArrays, context_dimension, context_features, load_split
from src.physical_state.training.trainer import TrainResult, calibrate, train_model

LOGGER = get_logger("models")


def new_version_name(prefix: str) -> str:
    return f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"


def checkpoint_path(config: PerceptronConfig, version: str):
    return config.path("checkpoints") / f"{version}.pt"


def build_model(config: PerceptronConfig, variant: str) -> StateEstimator:
    return StateEstimator(variant_config(config.model, variant), context_dimension(config))


def save_and_register(config: PerceptronConfig, database: PerceptronDatabase, model: StateEstimator, *,
                      version: str, variant: str, calibration: dict[str, float], training: dict[str, Any],
                      parent_version: str | None = None, training_run_id: str | None = None,
                      metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    path = checkpoint_path(config, version)
    if path.exists():
        raise PerceptronError(f"Checkpoint for version {version!r} already exists; versions are immutable")
    digest = save_checkpoint(path, model, variant=variant, context_features=context_features(config),
                             environments=list(config.scenarios.environments), calibration=calibration,
                             training=training)
    database.register_model_version(version, checkpoint_path=str(path), checkpoint_sha256=digest,
                                    parent_version=parent_version, training_run_id=training_run_id,
                                    metrics={"variant": variant, "calibration": calibration, **(metrics or {})})
    database.record_event("model_registered", {"version": version, "variant": variant, "parent": parent_version,
                                               "checkpoint": str(path), "sha256": digest})
    return database.get_model_version(version)


def train_new_model(config: PerceptronConfig, database: PerceptronDatabase, *, variant: str = "temporal",
                    version: str | None = None, seed: int | None = None, epochs: int | None = None,
                    promote: bool = False, on_epoch: Callable[[dict], None] | None = None,
                    train_override: SequenceArrays | None = None) -> dict[str, Any]:
    """Train a model from scratch on the fixed training split, calibrate it on validation data, register it."""
    seed = config.settings.base_seed if seed is None else seed
    version = version or new_version_name(variant)
    train = train_override if train_override is not None else load_split(config, Split.TRAIN)
    val = load_split(config, Split.VAL)
    calibration_set = SequenceArrays.concatenate([val, load_split(config, Split.VAL_HARD)])
    model = build_model(config, variant)
    database.record_event("training_started", {"version": version, "variant": variant, "seed": seed,
                                               "train_size": len(train), "val_size": len(val),
                                               "parameters": model.parameter_count()})
    LOGGER.info("Training %s (%s, %d params) on %d sequences", version, variant, model.parameter_count(), len(train))

    def epoch_callback(entry: dict) -> None:
        database.record_event("training_epoch", {"version": version, **entry})
        if on_epoch:
            on_epoch(entry)

    result: TrainResult = train_model(model, train, val, config.training, seed=seed, epochs=epochs,
                                      on_epoch=epoch_callback)
    calibration = calibrate(result.model, calibration_set, config.inference)
    training = {"seed": seed, "variant": variant, "train_fingerprint": train.fingerprint(), "train_size": len(train),
                "history": result.history, "best_epoch": result.best_epoch, "seconds": result.seconds,
                "parameters": model.parameter_count()}
    row = save_and_register(config, database, result.model, version=version, variant=variant,
                            calibration=calibration, training=training,
                            metrics={"best_val_loss": result.best_val_loss, "seconds": result.seconds})
    if promote:
        database.promote_to_production(version)
        database.record_event("model_promoted", {"version": version, "reason": "initial model"})
    LOGGER.info("Registered %s (best epoch %d, %.1fs, calibration %s)", version, result.best_epoch, result.seconds,
                calibration)
    return row


def load_predictor(config: PerceptronConfig, database: PerceptronDatabase, version: str | None = None, *,
                   mc_samples: int | None = None) -> tuple[Predictor, dict[str, Any]]:
    row = database.get_model_version(version) if version else database.get_production_model()
    if row is None:
        raise PerceptronError(
            f"Model version {version!r} is not registered" if version else
            "No production model yet. Train one first (dashboard: Setup → Train initial model).")
    predictor = Predictor.from_checkpoint(row["checkpoint_path"], config.inference,
                                          expected_sha256=row["checkpoint_sha256"], mc_samples=mc_samples)
    return predictor, row
