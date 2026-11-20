"""Shared fixtures: a tiny but complete configuration for fast end-to-end tests."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from src.physical_state.core.config import DEFAULT_CONFIG_DIR


def make_tiny_config_dir(root: Path) -> Path:
    directory = root / "config"
    shutil.copytree(DEFAULT_CONFIG_DIR, directory)
    settings = yaml.safe_load((directory / "settings.yaml").read_text(encoding="utf-8"))
    artifacts = root / "artifacts"
    settings["paths"] = {"artifacts_root": str(artifacts), "database": str(artifacts / "test.db"),
                         "checkpoints": str(artifacts / "checkpoints"), "reports": str(artifacts / "reports"),
                         "logs": str(artifacts / "logs")}
    settings["split_sizes"]["dev"] = {"train": 24, "val": 12, "val_hard": 12, "test_clean": 6, "test_hard": 6,
                                      "test_heldout_combo": 6, "loop_budget_per_iteration": 12}
    settings["logging"]["json_file"] = None
    (directory / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    scenarios = yaml.safe_load((directory / "scenarios.yaml").read_text(encoding="utf-8"))
    for env in scenarios["environments"].values():
        env["sequence_length"], env["image_size"] = 4, 32
    (directory / "scenarios.yaml").write_text(yaml.safe_dump(scenarios, sort_keys=False), encoding="utf-8")
    model = yaml.safe_load((directory / "model.yaml").read_text(encoding="utf-8"))
    model["encoder"].update(channels=[8, 12, 16, 16], embedding_dim=16)
    model["temporal"]["hidden_dim"] = 16
    model["heads"]["mask_size"] = 4
    (directory / "model.yaml").write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    training = yaml.safe_load((directory / "training.yaml").read_text(encoding="utf-8"))
    training["training"].update(epochs=2, batch_size=8, early_stopping_patience=2)
    training["retraining"]["epochs"] = 1
    training["inference"].update(mc_dropout_samples=2, batch_size=16)
    (directory / "training.yaml").write_text(yaml.safe_dump(training, sort_keys=False), encoding="utf-8")
    return directory


@pytest.fixture(scope="session")
def tiny_system(tmp_path_factory):
    """Datasets generated and an initial production model trained once for the whole session."""
    from src.physical_state.runtime import build_context
    from src.physical_state.training.dataset import ensure_datasets
    from src.physical_state.training.model_store import train_new_model

    root = tmp_path_factory.mktemp("tiny_system")
    ctx = build_context(make_tiny_config_dir(root), log=False)
    ensure_datasets(ctx.config, database=ctx.database)
    train_new_model(ctx.config, ctx.database, variant="temporal", version="tiny-base", promote=True, seed=1)
    return ctx
