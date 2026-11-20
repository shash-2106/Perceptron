"""Evaluate registered model versions on fixed dataset splits and record the reports."""
from __future__ import annotations

from typing import Any

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.schemas import Split
from src.physical_state.evaluation.metrics import compute_metrics, headline
from src.physical_state.perception.inference import Predictor
from src.physical_state.storage.database import PerceptronDatabase
from src.physical_state.training.dataset import SequenceArrays, load_split
from src.physical_state.training.model_store import load_predictor

METRIC_VERSION = 1
TEST_SPLITS = (Split.TEST_CLEAN, Split.TEST_HARD, Split.TEST_HELDOUT)
GATE_SPLITS = (Split.VAL, Split.VAL_HARD)


def evaluate_predictor(config: PerceptronConfig, predictor: Predictor, arrays: SequenceArrays, *, version: str,
                       eval_set: str) -> dict[str, Any]:
    predictions = predictor.predict_arrays(arrays)
    report = compute_metrics(arrays, predictions, change_threshold=predictor.change_threshold,
                             severity_bin_edges=config.settings.severity.bin_edges)
    report.update({
        "model_version": version, "eval_set": eval_set, "fingerprint": arrays.fingerprint(),
        "generator_version": config.settings.generator_version, "metric_version": METRIC_VERSION,
        "mc_samples": predictor.mc_samples, "headline": None,
    })
    report["headline"] = headline(report)
    return report


def evaluate_version(config: PerceptronConfig, database: PerceptronDatabase, version: str,
                     splits: tuple[Split, ...] = TEST_SPLITS, *, environments: list[str] | None = None,
                     mc_samples: int | None = None, record: bool = True) -> dict[str, dict[str, Any]]:
    predictor, row = load_predictor(config, database, version, mc_samples=mc_samples)
    reports = {}
    for split in splits:
        arrays = load_split(config, split, environments)
        report = evaluate_predictor(config, predictor, arrays, version=row["version"], eval_set=split.value)
        if record:
            database.record_evaluation(model_version=row["version"], eval_set=split.value,
                                       fingerprint=report["fingerprint"], report=report)
        reports[split.value] = report
    if record:
        database.record_event("model_evaluated", {
            "version": row["version"], "splits": [s.value for s in splits],
            "balanced_accuracy": {k: v["headline"]["balanced_accuracy"] for k, v in reports.items()}})
    return reports
