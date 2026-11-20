"""Phase 3: model, uncertainty, calibration, checkpoints and metrics."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.physical_state.core.config import load_config
from src.physical_state.core.exceptions import PerceptronError
from src.physical_state.core.schemas import Split
from src.physical_state.evaluation.metrics import auroc, compute_metrics, detection_summary
from src.physical_state.perception.checkpoints import load_checkpoint, save_checkpoint
from src.physical_state.perception.inference import PredictionBatch, Predictor
from src.physical_state.perception.state_estimator import StateEstimator, variant_config
from src.physical_state.perception.uncertainty import (
    binary_entropy,
    decide,
    expected_calibration_error,
    fit_temperature,
    risk_coverage,
    tune_uncertainty_threshold,
)
from src.physical_state.training.dataset import load_split
from src.physical_state.training.model_store import load_predictor

CONFIG = load_config()


def batch(b=2, t=8, s=64, c=9):
    rng = np.random.default_rng(0)
    return (rng.integers(0, 255, (b, t, s, s, 3), dtype=np.uint8), rng.integers(0, 255, (b, s, s, 3), dtype=np.uint8),
            rng.normal(size=(b, t, c)).astype(np.float32))


@pytest.mark.parametrize("variant", ["temporal", "frame_only", "no_context", "no_reference"])
def test_model_variants_produce_all_heads(variant):
    model = StateEstimator(variant_config(CONFIG.model, variant), context_dim=9)
    frames, reference, context = batch()
    predictor = Predictor(model, {"calibration": {}}, mc_samples=1)
    out = predictor.predict(frames, reference, context)
    assert out.change_probability.shape == (2,) and out.frame_probabilities.shape == (2, 8)
    assert out.type_probabilities.shape == (2, 5) and np.allclose(out.type_probabilities.sum(1), 1, atol=1e-5)
    assert out.mask_probabilities.shape == (2, 8, 8)
    assert set(out.decisions) <= {"normal", "changed", "ambiguous"}


def test_frame_only_ignores_earlier_frames():
    model = StateEstimator(variant_config(CONFIG.model, "frame_only"), context_dim=9).eval()
    frames, reference, context = batch()
    altered = frames.copy()
    altered[:, :-1] = 0
    p1 = Predictor(model, {"calibration": {}}, mc_samples=1).predict(frames, reference, context)
    p2 = Predictor(model, {"calibration": {}}, mc_samples=1).predict(altered, reference, context)
    assert np.allclose(p1.change_probability, p2.change_probability)
    temporal = StateEstimator(variant_config(CONFIG.model, "temporal"), context_dim=9).eval()
    q1 = Predictor(temporal, {"calibration": {}}, mc_samples=1).predict(frames, reference, context)
    q2 = Predictor(temporal, {"calibration": {}}, mc_samples=1).predict(altered, reference, context)
    assert not np.allclose(q1.change_probability, q2.change_probability)


def test_mc_dropout_is_stochastic_and_deterministic_mode_is_not():
    torch.manual_seed(0)
    model = StateEstimator(CONFIG.model, context_dim=9)
    frames, reference, context = batch()
    mc = Predictor(model, {"calibration": {}}, mc_samples=8).predict(frames, reference, context)
    assert (mc.change_std > 0).all()
    single = Predictor(model, {"calibration": {}}, mc_samples=1)
    assert np.allclose(single.predict(frames, reference, context).change_probability,
                       single.predict(frames, reference, context).change_probability)


def test_checkpoint_round_trip_and_tamper_detection(tmp_path):
    model = StateEstimator(CONFIG.model, context_dim=9)
    path = tmp_path / "m.pt"
    digest = save_checkpoint(path, model, variant="temporal", context_features=["a"], environments=["surface"],
                             calibration={"temperature": 1.5, "uncertainty_threshold": 0.7}, training={})
    loaded, metadata = load_checkpoint(path, expected_sha256=digest)
    assert metadata["calibration"]["temperature"] == 1.5
    for a, b in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(PerceptronError, match="SHA-256"):
        load_checkpoint(path, expected_sha256=digest)


def test_uncertainty_primitives():
    assert binary_entropy(np.array([0.5]))[0] == pytest.approx(1.0)
    assert binary_entropy(np.array([0.999]))[0] < 0.02
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 400).astype(float)
    believed = np.where(rng.random(400) < 0.2, 1 - labels, labels)   # 20 % of confident claims are wrong
    logits = (believed * 2 - 1) * 4 + rng.normal(0, 1, 400)          # → overconfident logits
    assert fit_temperature(logits, labels) > 1.0, "overconfidence must be softened"
    separable = (labels * 2 - 1) * 4 + rng.normal(0, 1, 400)          # never wrong → sharpening is optimal
    assert fit_temperature(separable, labels) < 1.0
    decisions = decide(np.array([0.9, 0.2, 0.55]), np.array([0.1, 0.2, 0.95]), change_threshold=0.5,
                       uncertainty_threshold=0.8)
    assert decisions.tolist() == ["changed", "normal", "ambiguous"]
    threshold, accuracy = tune_uncertainty_threshold(
        np.array([0.9, 0.1, 0.5, 0.52]), np.array([0.2, 0.2, 0.99, 0.97]),
        np.array(["changed", "normal", "ambiguous", "ambiguous"]), change_threshold=0.5)
    assert accuracy == 1.0 and threshold < 0.97
    perfect = expected_calibration_error(np.array([1.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0]))
    assert perfect == pytest.approx(0.0)
    curve, aurc = risk_coverage(np.array([0.1, 0.2, 0.9]), np.array([1, 1, 0]))
    assert curve[-1]["risk"] == pytest.approx(1 / 3) and aurc < 1 / 3 + 1e-9


def test_detection_metrics_by_hand():
    changed = np.array([1, 1, 0, 0, 0])
    predicted = np.array([True, False, True, False, False])
    summary = detection_summary(changed, predicted)
    assert summary["tp"] == 1 and summary["fn"] == 1 and summary["fp"] == 1 and summary["tn"] == 2
    assert summary["recall"] == 0.5 and summary["false_alarm_rate"] == pytest.approx(1 / 3)
    assert summary["balanced_accuracy"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert auroc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])) == 1.0
    assert auroc(np.array([0.5, 0.5]), np.array([1, 0])) == 0.5


def test_metrics_on_real_split_with_oracle_and_inverted_predictions(tiny_system):
    arrays = load_split(tiny_system.config, Split.TEST_HARD)
    n, t = len(arrays), arrays.frames.shape[1]
    m = arrays.masks.shape[-1]

    def fake(prob):
        return PredictionBatch(
            change_probability=prob, change_std=np.zeros(n), entropy=binary_entropy(prob), mutual_information=np.zeros(n),
            type_probabilities=np.eye(5)[arrays.defect], severity=arrays.severity.copy(),
            frame_probabilities=arrays.frame_present.copy(), mask_probabilities=(arrays.masks[:, -1] > 0.1).astype(float),
            decisions=decide(prob, binary_entropy(prob), change_threshold=0.5, uncertainty_threshold=1.0),
            change_logit=np.zeros(n))

    oracle = compute_metrics(arrays, fake(np.clip(arrays.changed, 0.01, 0.99)))
    assert oracle["detection"]["balanced_accuracy"] in (1.0, None) or oracle["detection"]["balanced_accuracy"] == 1.0
    assert oracle["false_alarm_rate_under_shift"] in (0.0, None)
    assert oracle["severity_mae"] in (0.0, None)
    inverted = compute_metrics(arrays, fake(np.clip(1 - arrays.changed, 0.01, 0.99)))
    if inverted["detection"]["balanced_accuracy"] is not None:
        assert inverted["detection"]["balanced_accuracy"] == 0.0
    assert {row["group"] for row in oracle["by_environment"]} == set(arrays.environments.tolist())


def test_trained_tiny_model_is_registered_calibrated_and_loadable(tiny_system):
    predictor, row = load_predictor(tiny_system.config, tiny_system.database)
    assert row["version"] == "tiny-base" and row["status"] == "production"
    calibration = row["metrics"]["calibration"]
    assert calibration["temperature"] > 0 and 0.2 <= calibration["uncertainty_threshold"] <= 1.0
    arrays = load_split(tiny_system.config, Split.VAL)
    out = predictor.predict_arrays(arrays)
    assert len(out) == len(arrays) and np.isfinite(out.change_probability).all()
