"""Regression gate: may a candidate model replace the current one?

Status semantics
----------------
INVALID  The comparison itself cannot be trusted: a required evaluation is
         missing, the two models were evaluated on different data (dataset
         fingerprint mismatch), with a different simulator/metric version, or a
         required metric is undefined. No decision is made.
FAIL     The comparison is valid but at least one criterion is violated.
PASS     Valid comparison and every criterion holds.

Criteria (configs/physical_state/training.yaml → regression) compare
candidate − current on the fixed ``val`` (typical conditions) and ``val_hard``
(hard conditions) splits. Test splits are never used here, so the reported test
results remain untouched by model selection.
"""
from __future__ import annotations

from typing import Any

from src.physical_state.core.config import PerceptronConfig, RegressionConfig
from src.physical_state.core.schemas import RegressionStatus, Split, utc_now
from src.physical_state.evaluation.evaluator import METRIC_VERSION, evaluate_predictor
from src.physical_state.storage.database import PerceptronDatabase
from src.physical_state.training.dataset import load_split
from src.physical_state.training.model_store import load_predictor

CLEAN, HARD = Split.VAL.value, Split.VAL_HARD.value


def _check(name: str, baseline: float | None, candidate: float | None, *, kind: str, limit: float,
           description: str) -> dict[str, Any]:
    if baseline is None or candidate is None:
        return {"name": name, "baseline": baseline, "candidate": candidate, "delta": None, "limit": limit,
                "kind": kind, "passed": None, "description": description}
    delta = candidate - baseline
    passed = delta >= -limit if kind == "max_drop" else delta <= limit if kind == "max_increase" else delta >= limit
    return {"name": name, "baseline": round(baseline, 5), "candidate": round(candidate, 5), "delta": round(delta, 5),
            "limit": limit, "kind": kind, "passed": bool(passed), "description": description}


def gate_decision(baseline: dict[str, dict], candidate: dict[str, dict], criteria: RegressionConfig) -> dict[str, Any]:
    problems = []
    for split in (CLEAN, HARD):
        if split not in baseline or split not in candidate:
            problems.append(f"missing evaluation on {split}")
            continue
        b, c = baseline[split], candidate[split]
        if b["fingerprint"] != c["fingerprint"]:
            problems.append(f"{split}: models were evaluated on different data (fingerprint mismatch)")
        if b.get("generator_version") != c.get("generator_version"):
            problems.append(f"{split}: simulator version differs")
        if b.get("metric_version") != c.get("metric_version"):
            problems.append(f"{split}: metric definitions differ")
        if not b.get("n") or not c.get("n"):
            problems.append(f"{split}: empty evaluation set")
    if problems:
        return {"status": RegressionStatus.INVALID.value, "checks": [], "reasons": problems}

    def h(report: dict, key: str):
        return report["headline"][key]

    checks = [
        _check("clean_balanced_accuracy", h(baseline[CLEAN], "balanced_accuracy"),
               h(candidate[CLEAN], "balanced_accuracy"), kind="max_drop", limit=criteria.max_clean_drop,
               description="Typical-condition performance must not regress"),
        _check("clean_false_alarm_rate", h(baseline[CLEAN], "false_alarm_rate"), h(candidate[CLEAN], "false_alarm_rate"),
               kind="max_increase", limit=criteria.max_clean_false_alarm_increase,
               description="False alarms under typical conditions must not grow"),
        _check("hard_balanced_accuracy", h(baseline[HARD], "balanced_accuracy"), h(candidate[HARD], "balanced_accuracy"),
               kind="min_improvement", limit=criteria.min_hard_improvement,
               description="Hard-condition performance must improve by at least the configured margin"),
        _check("hard_false_alarm_rate_under_shift", h(baseline[HARD], "false_alarm_rate_under_shift"),
               h(candidate[HARD], "false_alarm_rate_under_shift"), kind="max_increase",
               limit=criteria.max_hard_false_alarm_increase,
               description="Observation-induced false alarms must not grow"),
        _check("hard_miss_rate", h(baseline[HARD], "miss_rate"), h(candidate[HARD], "miss_rate"),
               kind="max_increase", limit=criteria.max_hard_miss_increase,
               description="Missed genuine changes must not grow"),
    ]
    base_env = {row["group"]: row for row in baseline[CLEAN]["by_environment"]}
    for row in candidate[CLEAN]["by_environment"]:
        if row["group"] in base_env:
            checks.append(_check(f"clean_balanced_accuracy[{row['group']}]",
                                 base_env[row["group"]]["balanced_accuracy"], row["balanced_accuracy"],
                                 kind="max_drop", limit=criteria.max_environment_clean_drop,
                                 description=f"No environment ({row['group']}) may regress on typical conditions"))
    undefined = [c["name"] for c in checks if c["passed"] is None]
    if undefined:
        return {"status": RegressionStatus.INVALID.value, "checks": checks,
                "reasons": [f"metric undefined: {name}" for name in undefined]}
    failed = [c for c in checks if not c["passed"]]
    return {"status": (RegressionStatus.FAIL if failed else RegressionStatus.PASS).value, "checks": checks,
            "reasons": [f"{c['name']}: Δ={c['delta']:+.4f} violates {c['kind']} {c['limit']}" for c in failed]}


def _cached_or_evaluate(config: PerceptronConfig, database: PerceptronDatabase, version: str, split: Split,
                        mc_samples: int) -> dict[str, Any]:
    arrays = load_split(config, split)
    fingerprint = arrays.fingerprint()
    for row in database.latest_evaluations():
        report = row["report"]
        if (row["model_version"] == version and row["eval_set"] == split.value and row["fingerprint"] == fingerprint
                and report.get("metric_version") == METRIC_VERSION and report.get("mc_samples") == mc_samples):
            return report
    predictor, _ = load_predictor(config, database, version, mc_samples=mc_samples)
    report = evaluate_predictor(config, predictor, arrays, version=version, eval_set=split.value)
    database.record_evaluation(model_version=version, eval_set=split.value, fingerprint=fingerprint, report=report)
    return report


def run_regression_gate(config: PerceptronConfig, database: PerceptronDatabase, *, baseline_version: str,
                        candidate_version: str) -> dict[str, Any]:
    mc = config.inference.mc_dropout_samples
    baseline, candidate = {}, {}
    errors = []
    for split in (Split.VAL, Split.VAL_HARD):
        try:
            baseline[split.value] = _cached_or_evaluate(config, database, baseline_version, split, mc)
            candidate[split.value] = _cached_or_evaluate(config, database, candidate_version, split, mc)
        except Exception as exc:  # an evaluation that cannot run makes the gate INVALID, not PASS/FAIL
            errors.append(f"{split.value}: {type(exc).__name__}: {exc}")
    if errors:
        decision = {"status": RegressionStatus.INVALID.value, "checks": [], "reasons": errors}
    else:
        decision = gate_decision(baseline, candidate, config.regression)
    report = {**decision, "baseline_version": baseline_version, "candidate_version": candidate_version,
              "criteria": config.regression.model_dump(), "evaluated_on": [CLEAN, HARD],
              "headline": {"baseline": {k: v["headline"] for k, v in baseline.items()},
                           "candidate": {k: v["headline"] for k, v in candidate.items()}},
              "created_at": utc_now()}
    database.record_regression(candidate_version=candidate_version, baseline_version=baseline_version,
                               status=report["status"], report=report)
    database.record_event("regression_gate", {"candidate": candidate_version, "baseline": baseline_version,
                                              "status": report["status"], "reasons": report["reasons"]})
    return report
