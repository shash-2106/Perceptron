# Multi-Generation Continual Learning

## 1. Mechanism (`multigen_replay_fraction`)

When adapting a non-base model (`parent_model != "<domain>-base"`), `prepare_dataset` in [graph.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/graph.py) samples up to `round(len(new_cases) * multigen_replay_fraction)` (`0.25` for `idd`, `0.0` for `pcb`) sequence-diverse approved hard cases from prior generations in SQLite (`store.hard_cases`), excluding any reserved evaluation sources.

## 2. Observed Second-Generation Results (`idd-p4-kd50` → Gen 2)

| Run | Parent | Prior-Gen HC Replay | Clean F1 Δ | Stressed F1 Δ | Recov. / Broken | Gate |
|---|---|---:|---:|---:|---:|---|
| `idd-20261201-234923` (pre-fix live) | `idd-p4-kd50` | 0 | `0.6960 → 0.6970` (`+0.0010`) | `0.6335 → 0.6285` (`-0.0050`) | 13 / 34 | **FAIL** |
| `idd-20261202-001352` (post-fix multigen) | `idd-p4-kd50` | 12 (25%) | `0.6960 → 0.7085` (`+0.0125`) | `0.6024 → 0.6120` (`+0.0096`) | 10 / 8 | **FAIL** (`0.0096 < 0.01`) |

- **Closure**: Adding persistent prior-generation hard-case replay eliminated the `-0.0050` stressed regression and cut newly broken cases from `34` to `8`, achieving positive clean (`+0.0125`) and stressed (`+0.0096`) gains. Because `0.0096` is below the `0.01` promotion threshold, the gate is **not** weakened and `idd-p4-kd50` remains the active IDD-AW model.
