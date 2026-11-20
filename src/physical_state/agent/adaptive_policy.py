"""Evidence-driven selection of the next stress conditions (the agent's "where should I look next?").

The search space is a set of *cells* (environment × observation condition ×
condition-severity bin × physical state). For each cell the agent keeps the
number of samples tested and how many were state-vs-observation failures under
the *current* model.

Selection: Thompson sampling with a pooled (empirical-Bayes) prior
------------------------------------------------------------------
* Each cell's failure rate has a Beta posterior. Its prior mean is the pooled
  failure rate of all tested cells sharing the same environment and condition
  (falling back to the global rate), with ``PRIOR_STRENGTH`` pseudo-observations.
  An untested cell therefore inherits evidence from its neighbours instead of
  being treated as "0 % failures".
* A failure rate is sampled from each posterior and the highest-sampled cells
  are tested next. High-failure cells are exploited and uncertain cells keep
  being explored, at a rate that falls automatically as evidence accumulates.
* After a model update, all counts are discounted (failures are relative to the
  model that produced them).

Every decision records, for each chosen cell, its counts, prior, posterior mean,
sampled value and a plain-language reason.
"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np

from src.physical_state.core.schemas import utc_now
from src.physical_state.core.seeding import derive_seed, make_rng
from src.physical_state.simulation.sampler import Cell

# Pseudo-observations given to the pooled prior. With 2, untested cells' Beta priors were so wide that
# 17 of 18 picks in a 3-iteration campaign were exploration; 4 keeps exploration but lets measured
# failures win (measured on campaign demo1-surface-illum-reflections, 2026-11-18).
PRIOR_STRENGTH = 4.0
Stats = dict[str, list[float]]  # cell key -> [trials, failures]


def _pooled_rates(stats: Stats) -> tuple[dict[str, float], float, dict[str, int]]:
    groups: dict[str, list[float]] = {}
    total_n = total_f = 0.0
    for key, (n, f) in stats.items():
        cell = Cell.from_key(key)
        group = groups.setdefault(f"{cell.environment}|{cell.condition}", [0.0, 0.0])
        group[0] += n
        group[1] += f
        total_n += n
        total_f += f
    global_rate = (total_f + 1) / (total_n + 2)
    rates = {g: (f + 1) / (n + 2) for g, (n, f) in groups.items() if n > 0}
    counts = {g: int(n) for g, (n, _) in groups.items()}
    return rates, global_rate, counts


def posterior(cell: Cell, stats: Stats) -> dict[str, float]:
    rates, global_rate, _ = _pooled_rates(stats)
    prior_mean = rates.get(f"{cell.environment}|{cell.condition}", global_rate)
    n, f = stats.get(cell.key, [0.0, 0.0])
    alpha = prior_mean * PRIOR_STRENGTH + f
    beta = (1 - prior_mean) * PRIOR_STRENGTH + (n - f)
    return {"trials": n, "failures": f, "prior_mean": prior_mean, "alpha": alpha, "beta": beta,
            "posterior_mean": alpha / (alpha + beta)}


def select_cells(cells: list[Cell], stats: Stats, *, budget: int, cells_per_iteration: int,
                 mode: Literal["adaptive", "random"], seed: int, iteration: int) -> dict[str, Any]:
    if not cells:
        raise ValueError("No cells to choose from")
    rng = make_rng(derive_seed(seed, "policy", iteration))
    k = max(1, min(cells_per_iteration, len(cells), budget))
    details = {cell.key: posterior(cell, stats) for cell in cells}
    if mode == "random":
        chosen_index = rng.choice(len(cells), size=k, replace=False)
        chosen = [cells[i] for i in chosen_index]
        samples = {cell.key: None for cell in chosen}
    else:
        samples = {cell.key: float(rng.beta(details[cell.key]["alpha"], details[cell.key]["beta"])) for cell in cells}
        chosen = sorted(cells, key=lambda c: (-samples[c.key], c.key))[:k]
    allocation = [budget // k + (1 if i < budget % k else 0) for i in range(k)]
    total_trials = sum(n for n, _ in stats.values())
    selected = []
    for cell, count in zip(chosen, allocation):
        d = details[cell.key]
        explored = d["trials"] > 0
        if mode == "random":
            reason = "uniform random selection (non-adaptive baseline mode)"
        elif explored:
            reason = (f"exploit: {int(d['failures'])}/{int(d['trials'])} failures so far, posterior mean "
                      f"{d['posterior_mean']:.2f}, sampled {samples[cell.key]:.2f}")
        else:
            reason = (f"explore: untested; prior from pooled {cell.environment}/{cell.condition} evidence "
                      f"{d['prior_mean']:.2f}, sampled {samples[cell.key]:.2f}")
        selected.append({
            "cell": cell.key, "environment": cell.environment, "condition": cell.condition,
            "severity_bin": cell.severity_bin, "physical_state": cell.defect_type, "samples": count,
            "trials": int(d["trials"]), "failures": int(d["failures"]),
            "prior_mean": round(d["prior_mean"], 4), "posterior_mean": round(d["posterior_mean"], 4),
            "sampled_failure_rate": None if samples[cell.key] is None else round(samples[cell.key], 4),
            "strategy": "exploitation" if explored else "exploration", "reason": reason,
        })
    tested_cells = sum(1 for n, _ in stats.values() if n > 0)
    sufficiency = ("insufficient" if total_trials < 2 * k else "limited" if total_trials < 10 * k else "sufficient")
    exploit = sum(1 for s in selected if s["strategy"] == "exploitation")
    if mode == "random":
        summary = f"Random mode: {k} cells chosen uniformly."
    elif total_trials == 0:
        summary = (f"No evidence yet: all {len(cells)} cells share the uninformative prior, so the first "
                   f"{k} cells are an exploratory draw.")
    else:
        top = selected[0]
        summary = (f"{exploit}/{k} cells exploit known failures, {k - exploit} explore. Highest: {top['cell']} "
                   f"({top['reason']}).")
    return {
        "iteration": iteration, "mode": mode, "budget": budget, "cells_considered": len(cells),
        "selected": selected, "summary": summary,
        "evidence": {"total_trials": int(total_trials), "cells_tested": tested_cells,
                     "cells_untested": len(cells) - tested_cells, "sufficiency": sufficiency},
        "created_at": utc_now(),
    }


def update_stats(stats: Stats, outcomes: list[tuple[str, bool]]) -> Stats:
    updated = {key: list(value) for key, value in stats.items()}
    for key, failed in outcomes:
        entry = updated.setdefault(key, [0.0, 0.0])
        entry[0] += 1
        entry[1] += 1 if failed else 0
    return updated


def discount(stats: Stats, factor: float) -> Stats:
    """Shrink evidence after a model update; failures were measured against the old model."""
    return {key: [n * factor, f * factor] for key, (n, f) in stats.items()}


def failure_table(stats: Stats) -> list[dict[str, Any]]:
    rows = []
    for key, (n, f) in stats.items():
        if n <= 0:
            continue
        cell = Cell.from_key(key)
        rows.append({"cell": key, "environment": cell.environment, "condition": cell.condition,
                     "severity_bin": cell.severity_bin, "physical_state": cell.defect_type,
                     "trials": round(n, 2), "failures": round(f, 2), "failure_rate": round(f / n, 4)})
    return sorted(rows, key=lambda r: (-r["failure_rate"], -r["trials"]))
