"""Phase 4: failure categories and adaptive policy behaviour."""
from __future__ import annotations

import numpy as np
import pytest

from src.physical_state.agent.adaptive_policy import discount, failure_table, posterior, select_cells, update_stats
from src.physical_state.core.config import load_config
from src.physical_state.core.schemas import FailureCategory as F
from src.physical_state.evaluation.failure_analyzer import analyze_sample
from src.physical_state.simulation.sampler import Cell, ScenarioSampler

CONFIG = load_config()


def analyze(**overrides):
    values = dict(changed=False, observable=True, defect=0, severity=0.0, onset=0, decision="normal",
                  change_probability=0.1, predicted_type=1, predicted_severity=0.0,
                  frame_probabilities=np.zeros(8), change_threshold=0.5)
    values.update(overrides)
    return analyze_sample(**values)


def test_correct_predictions_have_no_failures():
    assert analyze() == []
    frames = np.array([0, 0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    assert analyze(changed=True, defect=1, severity=0.6, onset=2, decision="changed", change_probability=0.9,
                   predicted_type=1, predicted_severity=0.55, frame_probabilities=frames) == []


def test_false_and_missed_state_changes():
    assert analyze(decision="changed", change_probability=0.8)[0] is F.FALSE_STATE_CHANGE
    assert analyze(changed=True, defect=2, severity=0.7, onset=3)[0] is F.MISSED_STATE_CHANGE


def test_type_severity_late_and_temporal_errors():
    late = np.array([0, 0, 0, 0, 0, 0.9, 0.9, 0.9])
    cats = analyze(changed=True, defect=1, severity=0.8, onset=1, decision="changed", change_probability=0.9,
                   predicted_type=3, predicted_severity=0.2, frame_probabilities=late)
    assert cats == [F.WRONG_DEFECT_TYPE, F.SEVERITY_ERROR, F.LATE_DETECTION]
    flip = np.array([0, 0.9, 0.2, 0.9, 0.9, 0.9, 0.9, 0.9])
    assert F.TEMPORAL_INCONSISTENCY in analyze(changed=True, defect=1, severity=0.5, onset=1, decision="changed",
                                               change_probability=0.9, predicted_type=1, predicted_severity=0.5,
                                               frame_probabilities=flip)
    transient = np.array([0, 0, 0.8, 0, 0, 0, 0, 0])
    assert analyze(frame_probabilities=transient) == [F.TEMPORAL_INCONSISTENCY]


def test_unobservable_cases_only_fail_on_confident_wrong_claims():
    assert analyze(observable=False, changed=True, defect=1, severity=0.5, decision="ambiguous") == []
    assert analyze(observable=False, changed=True, defect=1, severity=0.5, decision="normal") == [
        F.OVERCONFIDENT_UNOBSERVABLE]
    assert analyze(observable=False, decision="normal") == []
    assert analyze(decision="ambiguous", change_probability=0.45) == [F.UNCERTAIN]


# --------------------------------------------------------------------------- policy

CELLS = ScenarioSampler(CONFIG).cells(["surface"])


def test_policy_without_evidence_explores_reproducibly():
    first = select_cells(CELLS, {}, budget=24, cells_per_iteration=4, mode="adaptive", seed=3, iteration=1)
    again = select_cells(CELLS, {}, budget=24, cells_per_iteration=4, mode="adaptive", seed=3, iteration=1)
    assert [s["cell"] for s in first["selected"]] == [s["cell"] for s in again["selected"]]
    assert all(s["strategy"] == "exploration" for s in first["selected"])
    assert sum(s["samples"] for s in first["selected"]) == 24
    assert first["evidence"]["sufficiency"] == "insufficient"


def _selection_counts(cells, stats, k=1):
    from collections import Counter
    counts = Counter()
    for seed in range(20):
        decision = select_cells(cells, stats, budget=12, cells_per_iteration=k, mode="adaptive", seed=seed, iteration=2)
        counts.update(s["cell"] for s in decision["selected"])
    return counts


def test_policy_exploits_a_failing_cell_among_well_characterised_alternatives():
    bad = Cell("surface", "reflections", 4, "none")
    others = [Cell("surface", "exposure", b, "none") for b in range(5)]
    outcomes = [(bad.key, True)] * 18 + [(bad.key, False)] * 2
    for cell in others:
        outcomes += [(cell.key, False)] * 10
    stats = update_stats({}, outcomes)
    chosen = _selection_counts([bad, *others], stats)
    assert chosen[bad.key] >= 19, "a cell failing 90% of the time must be re-tested"
    assert posterior(bad, stats)["posterior_mean"] > 0.8


def test_policy_concentrates_on_the_failing_condition_and_avoids_the_safe_one():
    """With untested neighbours, Thompson sampling explores the failing condition's other cells (pooled prior)."""
    bad = Cell("surface", "reflections", 4, "none").key
    good = Cell("surface", "exposure", 0, "none").key
    stats = update_stats({}, [(bad, True)] * 18 + [(bad, False)] * 2 + [(good, False)] * 20)
    chosen = _selection_counts(CELLS, stats, k=3)
    reflections = sum(v for key, v in chosen.items() if Cell.from_key(key).condition == "reflections")
    assert reflections >= 0.6 * sum(chosen.values())
    assert chosen.get(good, 0) == 0


def test_pooled_prior_spreads_evidence_to_untested_neighbours():
    stats = update_stats({}, [(Cell("surface", "reflections", 4, "none").key, True)] * 10
                         + [(Cell("surface", "exposure", 0, "none").key, False)] * 10)
    neighbour = posterior(Cell("surface", "reflections", 3, "linear"), stats)
    untested_condition = posterior(Cell("surface", "sensor_noise", 3, "linear"), stats)
    safe_neighbour = posterior(Cell("surface", "exposure", 3, "linear"), stats)
    assert neighbour["trials"] == 0
    assert neighbour["prior_mean"] > untested_condition["prior_mean"] > safe_neighbour["prior_mean"]
    assert untested_condition["prior_mean"] == pytest.approx(11 / 22), "untested condition falls back to global rate"


def test_random_mode_and_discount_and_table():
    decision = select_cells(CELLS, {}, budget=10, cells_per_iteration=5, mode="random", seed=1, iteration=1)
    assert len({s["cell"] for s in decision["selected"]}) == 5
    stats = update_stats({}, [(CELLS[0].key, True), (CELLS[0].key, False)])
    assert discount(stats, 0.5)[CELLS[0].key] == [1.0, 0.5]
    assert failure_table(stats)[0]["failure_rate"] == 0.5
