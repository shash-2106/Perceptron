"""Controlled retraining: fine-tune a parent model on approved hard cases plus replay of the original data.

Replay (mixing in original training sequences) limits catastrophic forgetting.
The same ``fine_tune`` routine is used for the open-loop baseline, so the two
approaches differ only in *which* extra samples they train on.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.core.logging_setup import get_logger
from src.physical_state.core.schemas import Split
from src.physical_state.core.seeding import derive_seed, make_rng
from src.physical_state.perception.checkpoints import load_checkpoint
from src.physical_state.storage.database import PerceptronDatabase
from src.physical_state.training.dataset import SequenceArrays, arrays_from_records, load_split
from src.physical_state.training.model_store import save_and_register
from src.physical_state.training.trainer import calibrate, train_model

LOGGER = get_logger("retraining")


def replay_sample(config: PerceptronConfig, base_train: SequenceArrays, extra_count: int, seed: int
                  ) -> SequenceArrays:
    fraction = config.training.replay_fraction
    count = 0 if fraction <= 0 else int(round(extra_count * fraction / (1 - fraction))) if fraction < 1 \
        else len(base_train)
    count = min(max(count, 0), len(base_train))
    index = np.sort(make_rng(derive_seed(seed, "replay")).choice(len(base_train), size=count, replace=False))
    return base_train.subset(index)


def fine_tune(config: PerceptronConfig, database: PerceptronDatabase, *, parent_version: str, version: str,
              extra_train: SequenceArrays, extra_val: SequenceArrays | None, seed: int,
              training_run_id: str | None = None, epochs: int | None = None, origin: str = "closed_loop",
              on_epoch=None) -> dict[str, Any]:
    parent = database.get_model_version(parent_version)
    if parent is None:
        raise PerceptronError(f"Parent model {parent_version!r} is not registered")
    model, metadata = load_checkpoint(parent["checkpoint_path"], expected_sha256=parent["checkpoint_sha256"])
    base_train = load_split(config, Split.TRAIN)
    replay = replay_sample(config, base_train, len(extra_train), seed)
    train_set = SequenceArrays.concatenate([extra_train, replay])
    val_parts = [load_split(config, Split.VAL)] + ([extra_val] if extra_val is not None and len(extra_val) else [])
    val_set = SequenceArrays.concatenate(val_parts)
    epochs = epochs or config.retraining.epochs
    LOGGER.info("Fine-tuning %s → %s on %d new + %d replay sequences for %d epochs", parent_version, version,
                len(extra_train), len(replay), epochs)
    database.record_event("retraining_started", {"version": version, "parent": parent_version, "origin": origin,
                                                 "new_samples": len(extra_train), "replay_samples": len(replay),
                                                 "epochs": epochs, "training_run_id": training_run_id})

    def epoch_callback(entry: dict) -> None:
        database.record_event("training_epoch", {"version": version, **entry})
        if on_epoch:
            on_epoch(entry)

    result = train_model(model, train_set, val_set, config.training, seed=seed, epochs=epochs,
                         learning_rate=config.training.learning_rate * config.retraining.learning_rate_scale,
                         on_epoch=epoch_callback)
    calibration_set = SequenceArrays.concatenate([load_split(config, Split.VAL), load_split(config, Split.VAL_HARD)])
    calibration = calibrate(result.model, calibration_set, config.inference)
    training = {"seed": seed, "variant": metadata["variant"], "origin": origin, "parent_version": parent_version,
                "new_samples": len(extra_train), "replay_samples": len(replay),
                "new_sample_fingerprint": extra_train.fingerprint(), "history": result.history,
                "best_epoch": result.best_epoch, "seconds": result.seconds}
    return save_and_register(config, database, result.model, version=version, variant=metadata["variant"],
                             calibration=calibration, training=training, parent_version=parent_version,
                             training_run_id=training_run_id,
                             metrics={"best_val_loss": result.best_val_loss, "seconds": result.seconds,
                                      "origin": origin})


def execute_training_run(config: PerceptronConfig, database: PerceptronDatabase, run_id: str, *, version: str,
                         seed: int, epochs: int | None = None, on_epoch=None) -> dict[str, Any]:
    """Run an *approved* training run: only cases still eligible after review are used."""
    run = database.get_training_run(run_id)
    if run is None:
        raise PerceptronError(f"Unknown training run {run_id!r}")
    if run["status"] != "approved":
        raise PerceptronError(f"Training run {run_id} is {run['status']}; it must be approved before training")
    manifest = run["manifest"]
    mode = (run.get("approval") or {}).get("mode", "human")
    allowed_status = {"human_approved"} if mode == "human" else {"human_approved", "auto_verified_simulator"}
    cases = {c["case_id"]: c for c in database.list_hard_cases(case_ids=manifest["case_ids"])
             if c["label_status"] in allowed_status}
    train_cases = [cases[c] for c in manifest["train_case_ids"] if c in cases]
    val_cases = [cases[c] for c in manifest["val_case_ids"] if c in cases]
    if not train_cases:
        raise PerceptronError("No approved hard cases remain in the training portion of this batch")
    database.update_training_run(run_id, status="running")
    try:
        def arrays_for(selected: list[dict]) -> SequenceArrays | None:
            if not selected:
                return None
            return arrays_from_records(config, [database.get_sample(c["sample_id"]) for c in selected], verify=True)

        row = fine_tune(config, database, parent_version=run["parent_version"], version=version,
                        extra_train=arrays_for(train_cases), extra_val=arrays_for(val_cases), seed=seed,
                        training_run_id=run_id, epochs=epochs, origin="closed_loop", on_epoch=on_epoch)
    except Exception as exc:
        database.update_training_run(run_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    database.update_training_run(run_id, status="completed", candidate_version=version)
    return row
