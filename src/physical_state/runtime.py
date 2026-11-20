"""Process-wide context: configuration, database, logging, job manager."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.physical_state.core.config import DEFAULT_CONFIG_DIR, PerceptronConfig, load_config

# Point the CLI, the dashboard and their background jobs at another configuration (used by tests).
CONFIG_DIR_ENV = "PERCEPTRON_CONFIG_DIR"


def configured_dir() -> str:
    return os.environ.get(CONFIG_DIR_ENV) or str(DEFAULT_CONFIG_DIR)
from src.physical_state.core.logging_setup import configure_logging
from src.physical_state.storage.database import PerceptronDatabase
from src.physical_state.storage.jobs import JobManager


@dataclass
class AppContext:
    config: PerceptronConfig
    database: PerceptronDatabase
    jobs: JobManager


def build_context(config_dir: str | Path | None = None, *, profile: str | None = None,
                  log: bool = True) -> AppContext:
    config = load_config(config_dir or configured_dir(), run_profile=profile)
    if log:
        configure_logging(config.settings.logging.level, config.path("logs") / "perceptron.jsonl")
    database = PerceptronDatabase(config.path("database"))
    jobs = JobManager(config.path("artifacts_root") / "jobs")
    return AppContext(config=config, database=database, jobs=jobs)
