
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.evaluation.benchmark import run_benchmark
from src.evaluation.compare_models import compare_models
from src.evaluation.regression_gate import evaluate_regression


@pytest.fixture
def benchmark_data():
    return {
        "experiment": {
            "name": "baseline",
            "domain": "domain1_pcb",
            "split": "val",
        },
        "artifacts": {
            "data_config_sha256": "config_hash",
        },
        "evaluation": {
            "imgsz": 640,
            "batch": 8,
            "device": "cpu",
        },
        "metrics": {
            "overall": {
                "precision": 0.80,
                "recall": 0.70,
                "map50": 0.75,
                "map50_95": 0.55,
            },
            "per_class": {
                "0": {
                    "class_name": "Open",
                    "precision": 0.85,
                    "recall": 0.72,
                    "map50": 0.78,
                    "map50_95": 0.60,
                }
            },
        },
    }


@pytest.fixture
def dataset_config(tmp_path):
    config = tmp_path / "domain1_pcb.yaml"
    config.write_text(
        "path: dummy_dataset\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: Open\n",
        encoding="utf-8",
    )
    return config


@pytest.fixture
def checkpoint(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"synthetic-checkpoint")
    return weights


# --------------------------------------------------
# Benchmark tests
# --------------------------------------------------

def test_benchmark_runs_with_mocked_evaluator(
    dataset_config,
    checkpoint,
    tmp_path,
):
    output = tmp_path / "baseline.json"

    fake_metrics = {
        "overall": {
            "precision": 0.80,
            "recall": 0.70,
            "map50": 0.75,
            "map50_95": 0.55,
        },
        "per_class": {},
    }

    with patch(
        "src.evaluation.benchmark.evaluate_model",
        return_value=fake_metrics,
    ) as mock_evaluator:

        result = run_benchmark(
            weights_path=checkpoint,
            data_yaml=dataset_config,
            split="val",
            imgsz=640,
            batch=8,
            device="cpu",
            output_path=output,
            experiment_name="test_baseline",
        )

    mock_evaluator.assert_called_once()

    assert result["metrics"] == fake_metrics
    assert result["experiment"]["name"] == "test_baseline"
    assert output.exists()

    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["metrics"] == fake_metrics


def test_benchmark_rejects_missing_checkpoint(
    dataset_config,
    tmp_path,
):
    with pytest.raises(FileNotFoundError):
        run_benchmark(
            weights_path=tmp_path / "missing.pt",
            data_yaml=dataset_config,
        )


def test_benchmark_rejects_missing_config(
    checkpoint,
    tmp_path,
):
    with pytest.raises(FileNotFoundError):
        run_benchmark(
            weights_path=checkpoint,
            data_yaml=tmp_path / "missing.yaml",
        )


# --------------------------------------------------
# Model comparison tests
# --------------------------------------------------

def test_compare_models_calculates_metric_deltas(
    tmp_path,
    benchmark_data,
):
    baseline = benchmark_data.copy()

    candidate = {
        **benchmark_data,
        "experiment": {
            **benchmark_data["experiment"],
            "name": "candidate",
        },
        "metrics": {
            "overall": {
                "precision": 0.82,
                "recall": 0.75,
                "map50": 0.78,
                "map50_95": 0.57,
            },
            "per_class": {},
        },
    }

    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"

    baseline_path.write_text(json.dumps(baseline))
    candidate_path.write_text(json.dumps(candidate))

    result = compare_models(
        baseline_path,
        candidate_path,
    )

    assert result["overall"]["precision"]["delta"] == pytest.approx(0.02)
    assert result["overall"]["recall"]["delta"] == pytest.approx(0.05)
    assert result["overall"]["map50"]["delta"] == pytest.approx(0.03)


def test_compare_models_handles_missing_class(
    tmp_path,
    benchmark_data,
):
    baseline = benchmark_data
    candidate = {
        **benchmark_data,
        "metrics": {
            **benchmark_data["metrics"],
            "per_class": {},
        },
    }

    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"

    baseline_path.write_text(json.dumps(baseline))
    candidate_path.write_text(json.dumps(candidate))

    result = compare_models(
        baseline_path,
        candidate_path,
    )

    assert result["per_class"]["0"]["status"] == "missing_from_one_model"


# --------------------------------------------------
# Regression gate tests
# --------------------------------------------------

def test_regression_gate_passes_within_tolerance(
    benchmark_data,
):
    baseline = benchmark_data
    candidate = {
        **benchmark_data,
        "metrics": {
            "overall": {
                "precision": 0.795,
                "recall": 0.70,
                "map50": 0.75,
                "map50_95": 0.55,
            }
        },
    }

    result = evaluate_regression(baseline, candidate)

    assert result["passed"] is True
    assert result["status"] == "PASS"


def test_regression_gate_accepts_metrics_evaluator_map_key_casing(benchmark_data):
    baseline = {
        **benchmark_data,
        "metrics": {"overall": {
            "precision": 0.80,
            "recall": 0.70,
            "mAP50": 0.75,
            "mAP50_95": 0.55,
        }},
    }
    candidate = {
        **baseline,
        "metrics": {"overall": {
            "precision": 0.80,
            "recall": 0.70,
            "mAP50": 0.75,
            "mAP50_95": 0.55,
        }},
    }

    result = evaluate_regression(baseline, candidate)

    assert result["status"] == "PASS"
    assert result["metrics"]["map50"]["status"] == "PASS"
    assert result["metrics"]["map50_95"]["status"] == "PASS"


def test_regression_gate_fails_beyond_tolerance(
    benchmark_data,
):
    baseline = benchmark_data
    candidate = {
        **benchmark_data,
        "metrics": {
            "overall": {
                "precision": 0.75,
                "recall": 0.70,
                "map50": 0.75,
                "map50_95": 0.55,
            }
        },
    }

    result = evaluate_regression(baseline, candidate)

    assert result["passed"] is False
    assert result["status"] == "FAIL"


def test_regression_gate_rejects_domain_mismatch(
    benchmark_data,
):
    baseline = benchmark_data
    candidate = {
        **benchmark_data,
        "experiment": {
            **benchmark_data["experiment"],
            "domain": "domain2_driving",
        },
    }

    result = evaluate_regression(baseline, candidate)

    assert result["status"] == "INVALID"
    assert "Domain mismatch." in result["errors"]


def test_regression_gate_rejects_dataset_mismatch(
    benchmark_data,
):
    baseline = benchmark_data
    candidate = {
        **benchmark_data,
        "artifacts": {
            "data_config_sha256": "different_hash",
        },
    }

    result = evaluate_regression(baseline, candidate)

    assert result["status"] == "INVALID"
    assert "Dataset configuration mismatch." in result["errors"]


def test_regression_gate_rejects_evaluation_setting_mismatch(
    benchmark_data,
):
    baseline = benchmark_data
    candidate = {
        **benchmark_data,
        "evaluation": {
            **benchmark_data["evaluation"],
            "imgsz": 1280,
        },
    }

    result = evaluate_regression(baseline, candidate)

    assert result["status"] == "INVALID"
    assert "Evaluation settings mismatch." in result["errors"]
