"""Focused tests for Closed-Loop Reliability Remediation Phase 1."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest
import yaml

from src.closed_loop import evaluation, hardware, perception, runner, training
from src.closed_loop.domains import PROJECT_ROOT, audit_partition_leakage, get_domain, pools, relpath, split_images
from src.closed_loop.store import Store


# --------------------------------------------------------------------------- Hardware & config propagation


def test_hardware_detection_and_explicit_device_resolution(monkeypatch):
    hw = hardware.detect_hardware()
    assert "cpu" in hw["available_devices"]
    assert hw["safe_batch_cap"] >= 4
    auto = hardware.resolve_device("auto")
    assert auto["device"] == hw["recommended_device"]
    assert auto["override"] is False

    cpu = hardware.resolve_device("cpu")
    assert cpu["device"] == "cpu" and cpu["override"] is True

    # Never silently fall back when an explicit accelerator is unavailable
    monkeypatch.setattr(hardware.torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="not available"):
        hardware.resolve_device("cuda")
    if not hw["mps_available"]:
        with pytest.raises(ValueError, match="not available"):
            hardware.resolve_device("mps")
    with pytest.raises(ValueError, match="Unsupported device"):
        hardware.resolve_device("tpu")


def test_runner_create_run_validates_and_propagates_device(tmp_path):
    if not get_domain("pcb").available()[0]:
        pytest.skip("pcb domain unavailable")
    store = Store(tmp_path / "perceptron.db")
    img = relpath(pools("pcb")["probe"][0])
    run_id = runner.create_run(store, "pcb", img, {"device": "cpu", "epochs": 1})
    run = store.get_run(run_id)
    assert run["config"]["device"] == "cpu"

    store2 = Store(tmp_path / "perceptron2.db")
    with pytest.raises(ValueError, match="Unsupported device"):
        runner.create_run(store2, "pcb", img, {"device": "bogus"})


# --------------------------------------------------------------------------- Training & OOM recovery


def test_write_dataset_never_aliases_val_to_train(tmp_path):
    if not get_domain("pcb").available()[0]:
        pytest.skip("pcb domain unavailable")
    replay = list(split_images("pcb", "train")[:2])
    val_imgs = list(pools("pcb")["calibration"][:2])
    info = training.write_dataset("pcb", tmp_path / "ds", [], replay, val_images=val_imgs)
    cfg = yaml.safe_load(Path(info["config"]).read_text(encoding="utf-8"))
    assert cfg["train"] == "images/train"
    assert cfg["val"] == "images/val"
    assert cfg["val"] != cfg["train"]
    assert info["val_images"] == 2


def test_finetune_preserves_sgd_nbs_freeze_and_oom_recovery(monkeypatch, tmp_path):
    calls = []

    class FakeYOLO:
        def __init__(self, path):
            self.path = path

        def add_callback(self, name, fn):
            pass

        def train(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            weights = Path(kwargs["project"]) / kwargs["name"] / "weights" / "last.pt"
            weights.parent.mkdir(parents=True, exist_ok=True)
            weights.write_bytes(b"fake")

    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    ckpt = tmp_path / "parent.pt"
    ckpt.write_bytes(b"parent")
    cfg = tmp_path / "data.yaml"
    cfg.write_text("path: .\ntrain: images/train\nval: images/val\nnames: {0: a}\n", encoding="utf-8")

    telemetry = {}
    out = training.finetune(ckpt, cfg, tmp_path / "out", epochs=3, batch=8, lr0=0.002,
                            seed=7, on_epoch=lambda _: None, freeze=10, device="cpu", telemetry_out=telemetry)
    assert out.is_file()
    assert len(calls) == 2
    assert calls[0]["batch"] == 8 and calls[0]["nbs"] == 8
    assert calls[1]["batch"] == 4 and calls[1]["nbs"] == 4
    assert calls[1]["optimizer"] == "SGD"
    assert calls[1]["lr0"] == 0.002 and calls[1]["lrf"] == 0.1 and calls[1]["momentum"] == 0.9
    assert calls[1]["freeze"] == 10
    assert telemetry["device"] == "cpu"
    assert telemetry["actual_batch"] == 4
    assert telemetry["adjustments"][0]["reason"] == "oom_recovery"


# --------------------------------------------------------------------------- Checkpoint compatibility & leakage


def test_checkpoint_class_compatibility():
    from ultralytics import YOLO
    for dom_key in ("idd", "pcb"):
        dom = get_domain(dom_key)
        if not dom.available()[0]:
            continue
        ckpt_names = {int(k): str(v) for k, v in YOLO(str(PROJECT_ROOT / dom.base_checkpoint)).names.items()}
        assert ckpt_names == dom.class_names, f"{dom_key} checkpoint names {ckpt_names} != {dom.class_names}"


def test_partition_leakage_is_zero():
    for dom_key in ("idd", "pcb"):
        if not get_domain(dom_key).available()[0]:
            continue
        audit = audit_partition_leakage(dom_key)
        assert audit["clean"] is True, f"Leakage detected in {dom_key}: {audit['overlaps']}"


# --------------------------------------------------------------------------- Benchmark determinism


def test_benchmark_manifest_determinism():
    if not get_domain("pcb").available()[0]:
        pytest.skip("pcb domain unavailable")
    base = PROJECT_ROOT / "artifacts" / "closed_loop_test" / f"manifest-{uuid.uuid4().hex[:6]}"
    d1 = base / "r1"
    d2 = base / "r2"
    try:
        items1 = evaluation.build_heldout("pcb", "run1", ["blur"], (0.3, 0.8), 2, d1, benchmark_id="pcb-v1")
        items2 = evaluation.build_heldout("pcb", "run2", ["blur"], (0.3, 0.8), 2, d2, benchmark_id="pcb-v1")
        assert len(items1) == len(items2) == 4
        for a, b in zip(items1, items2):
            assert a["item_id"] == b["item_id"]
            assert a["seed"] == b["seed"]
            assert a["severity"] == b["severity"]
            assert a["sha256"] == b["sha256"]
        manifest = json.loads((d1 / "heldout_manifest.json").read_text(encoding="utf-8"))
        assert manifest["manifest_version"] == evaluation.MANIFEST_VERSION
        assert manifest["benchmark_id"] == "pcb-v1"
    finally:
        shutil.rmtree(base, ignore_errors=True)


# --------------------------------------------------------------------------- False-positive accounting & sweeps


def test_false_positive_classification_and_diagnostics():
    truth = [{"class_id": 0, "class_name": "car", "bbox_xyxy": [10, 10, 50, 50]}]
    preds = [
        {"class_id": 0, "class_name": "car", "confidence": 0.90, "bbox_xyxy": [10, 10, 50, 50]},  # TP
        {"class_id": 0, "class_name": "car", "confidence": 0.60, "bbox_xyxy": [12, 12, 48, 48]},  # duplicate
        {"class_id": 1, "class_name": "bus", "confidence": 0.30, "bbox_xyxy": [100, 100, 140, 140]},  # background hallucination
    ]
    sc = perception.score(preds, truth)
    assert sc["tp"] == 1 and sc["fp"] == 2 and sc["fn"] == 0
    fp_types = [fp["fp_type"] for fp in sc["fp_details"]]
    assert fp_types == ["duplicate_detection", "background_hallucination"]

    diag = perception.aggregate_fp_diagnostics([
        {"item": {"item_id": "i1", "condition": "fog", "severity": 0.8}, "score": sc}
    ])
    assert diag["total_fp"] == 2
    assert diag["by_type"] == {"background_hallucination": 1, "duplicate_detection": 1}
    assert diag["by_condition"]["fog"]["total"] == 2
    assert diag["by_severity"]["high"]["total"] == 2
    assert diag["by_predicted_class"]["bus"]["background_hallucination"] == 1
    assert diag["by_confidence"]["<0.35"]["background_hallucination"] == 1


def test_threshold_sweep_forbids_final_test(tmp_path):
    store = Store(tmp_path / "perceptron.db")
    with pytest.raises(ValueError, match="final_test"):
        perception.threshold_sweep(store, "idd-base", "idd", [], partition="final_test")


# --------------------------------------------------------------------------- Regression gate edge cases


def test_regression_gate_legacy_vs_expanded_and_edge_cases():
    base = {"objects": 20, "recall": 0.60, "precision": 0.85, "f1": 0.703,
            "by_condition": {"fog": {"precision": 0.85, "recall": 0.60, "f1": 0.703}}}
    # Recall jumped, stressed F1 gained +0.02, but stressed precision dropped by 0.12 (0.85 -> 0.73)
    prec_drop = {"objects": 20, "recall": 0.72, "precision": 0.73, "f1": 0.725,
                 "by_condition": {"fog": {"precision": 0.73, "recall": 0.72, "f1": 0.725}}}
    clean = {"objects": 20, "recall": 0.80, "precision": 0.85, "f1": 0.824}
    recovery = {"totals": {"previously_failed": 8, "recovered": 4, "newly_broken": 1}}

    verdict = evaluation.gate(base, prec_drop, clean, clean, recovery)
    assert verdict["legacy_status"] == "PASS"
    assert verdict["expanded_status"] == "FAIL"
    assert verdict["status"] == "FAIL"
    assert verdict["condition_regressions"]["fog"]["regressed"] is True

    # Edge cases -> INVALID
    empty = {"objects": 0, "recall": None, "precision": None, "f1": None}
    assert evaluation.gate(empty, prec_drop, clean, clean, recovery)["status"] == "INVALID"
    undef = {"objects": 20, "recall": 0.6, "precision": None, "f1": 0.7}
    assert evaluation.gate(undef, prec_drop, clean, clean, recovery)["status"] == "INVALID"
    mismatch = evaluation.gate(
        base, prec_drop, clean, clean, recovery,
        before_items=[{"item": {"item_id": "a", "source_image": "x", "condition": None, "severity": 0.0}}],
        after_items=[{"item": {"item_id": "b", "source_image": "x", "condition": None, "severity": 0.0}}],
    )
    assert mismatch["status"] == "INVALID"
