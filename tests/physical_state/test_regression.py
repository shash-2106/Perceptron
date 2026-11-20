"""Phase 5: regression gate PASS / FAIL / INVALID semantics."""
from __future__ import annotations

import copy

from src.physical_state.core.config import RegressionConfig
from src.physical_state.evaluation.regression import gate_decision

CRITERIA = RegressionConfig()


def report(balanced=0.8, fa=0.1, fa_shift=0.15, miss=0.2, env_balanced=0.8, fingerprint="f1"):
    return {"n": 100, "fingerprint": fingerprint, "generator_version": "sim", "metric_version": 1,
            "headline": {"balanced_accuracy": balanced, "false_alarm_rate": fa,
                         "false_alarm_rate_under_shift": fa_shift, "miss_rate": miss},
            "by_environment": [{"group": "surface", "balanced_accuracy": env_balanced}]}


def pair(**hard):
    base = {"val": report(fingerprint="v"), "val_hard": report(balanced=0.7, fingerprint="h")}
    candidate = copy.deepcopy(base)
    candidate["val_hard"] = report(fingerprint="h", **{"balanced": 0.75, **hard})
    return base, candidate


def test_pass_when_hard_improves_and_nothing_regresses():
    base, candidate = pair()
    result = gate_decision(base, candidate, CRITERIA)
    assert result["status"] == "PASS" and all(c["passed"] for c in result["checks"])


def test_fail_when_hard_performance_drops():
    base, candidate = pair(balanced=0.65)
    result = gate_decision(base, candidate, CRITERIA)
    assert result["status"] == "FAIL"
    assert any("hard_balanced_accuracy" in reason for reason in result["reasons"])


def test_fail_when_clean_or_environment_regresses_despite_hard_gain():
    base, candidate = pair()
    candidate["val"] = report(balanced=0.7, env_balanced=0.6, fingerprint="v")
    result = gate_decision(base, candidate, CRITERIA)
    failed = {c["name"] for c in result["checks"] if not c["passed"]}
    assert result["status"] == "FAIL"
    assert {"clean_balanced_accuracy", "clean_balanced_accuracy[surface]"} <= failed


def test_fail_when_false_alarms_under_shift_grow():
    base, candidate = pair(fa_shift=0.3)
    assert gate_decision(base, candidate, CRITERIA)["status"] == "FAIL"


def test_invalid_on_different_evaluation_data():
    base, candidate = pair()
    candidate["val_hard"]["fingerprint"] = "other"
    result = gate_decision(base, candidate, CRITERIA)
    assert result["status"] == "INVALID" and "fingerprint" in result["reasons"][0]


def test_invalid_on_missing_split_version_mismatch_or_undefined_metric():
    base, candidate = pair()
    del candidate["val"]
    assert gate_decision(base, candidate, CRITERIA)["status"] == "INVALID"
    base, candidate = pair()
    candidate["val"]["generator_version"] = "sim-2"
    assert gate_decision(base, candidate, CRITERIA)["status"] == "INVALID"
    base, candidate = pair()
    candidate["val_hard"]["headline"]["miss_rate"] = None
    result = gate_decision(base, candidate, CRITERIA)
    assert result["status"] == "INVALID" and "undefined" in result["reasons"][0]
