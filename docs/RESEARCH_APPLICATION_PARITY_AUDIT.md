# Perceptron — Research-to-Application Parity and Multi-Generation Learning Audit

## 1. Failed Live Run Root Causes (`idd-20261201-234923`)

Inspected [perceptron.db](file:///Users/shash/Downloads/5th_el/Perceptron/artifacts/closed_loop/perceptron.db) and `artifacts/closed_loop/runs/idd-20261201-234923/`:

- **Observed outcome**: `status="completed"`, `parent="idd-p4-kd50"`, `cand="idd-idd-20261201-234923"`, stressed F1 `0.6335 → 0.6285`, stressed recall `0.5502 → 0.5181`, clean recall `0.6345 → 0.6145`, recovered `13/315`, newly broken `34`, Gate `FAIL` (`idd-p4-kd50` preserved).
- **KD did execute** (`kd_enabled=True`, `kd_weight=0.5`, `kd_conf_thresh=0.35`, `230` optimizer steps, `281.7s`, `964.4 MiB` peak RSS, `kd_loss` `0.0887 → 0.1087`, `~3150` confident anchors/epoch; `weight_l2_delta=0.9159`, `bn_stat_l2_delta=1.3544`).
- **Four root causes of failure**:
  1. **2× Hard-case duplication & extreme severity**: `graph.py` generated `max_conditions=2` (`low_light`, `fog`) for every `related` image (`92` approved HC from `48` unique sources) and allowed severity up to `1.0` (`band=[0.25, 1.0]`).
  2. **Overlapping replay & rare-class starvation**: `prepare_dataset` forced all `48` `related` images into the `92` replay slots, leaving `class 4 (bus)` with only **9 boxes** (`truck=10`, `auto_rickshaw=18`, vs `car=523`).
  3. **Forced empty-label negative replay**: `prepare_dataset` injected `9` empty-label images into replay (vs `0` in `IDD-P4-KD50`), suppressing recall (`-0.032` stressed recall, `+0.052` stressed precision).
  4. **Multi-generation shift without prior hard-case replay**: Adapting `idd-p4-kd50` (Gen 2) with zero Gen-1 hard-case replay caused forgetting on Gen-1 improvements (`34` newly broken).

---

## 2. Exact Research-vs-Production Differences

| Dimension | `scripts/run_phase4.py` (`IDD-P4-KD50`) | `graph.py` (Before Parity Fix) | `graph.py` (After Parity Fix) |
|---|---|---|---|
| Conditions per source | 1 (rotated) | `max_conditions=2` (all conditions/source) | 1 per `related` source when `sequence_diverse=True` |
| Training severity upper bound | `0.55–0.75` (`<=0.85`) | `band[1] = 1.0` | `min(0.85, band[1])` when `sequence_diverse=True` |
| Replay overlap with HC sources | **0** (disjoint) | `48/92` overlapped `related` sources | **0** (disjoint when `class_balanced_replay=True`) |
| Empty-label negative replay | `0` | `~10%` forced (`9/92`) | Configurable `negative_replay_fraction` (`0.0` for `idd`) |
| Multi-gen prior HC replay | N/A (Gen 1) | `0` | Configurable `multigen_replay_fraction` (`0.25` for `idd`) |
| Benchmark mismatch (`0.6677` vs `0.6335`) | `phase2-idd-v1`: `['fog','rain','low_light'] @ [0.35, 0.85]` | `idd-v1`: `['low_light','fog'] @ [0.25, 1.0]` | Both clean F1 identical (`0.6960`); benchmark spec recorded |

---

## 3. Controlled Production-Pipeline Reproduction (`idd-repro-kd50`)

Executed `IDD-P4-KD50` through the actual LangGraph `retrain`, `regression_evaluation`, and `register_model` nodes in an isolated scratch DB ([repro_result.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase4/parity_audit/repro_result.json)):

- **Metrics**: Clean F1 `0.6960` (`== 0.6960` ref), Stressed F1 `0.6677` (`== 0.6677` ref), Gate **`PASS`**.
- **Weight-level parity**: `changed_tensors = 0` of `475`, `weight_l2_delta = 0.0`, `batchnorm_stat_l2_delta = 0.0` (**bit-for-bit identical**).

---

## 4. Autonomous Hard-Case Selection Results (`idd-20261202-001000`)

Full 16-node autonomous LangGraph run from `idd-base` with parity fixes ([autonomous_result.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase4/parity_audit/autonomous_result.json)):

- **Dataset**: `53` generated → `51` verified hard cases (`49` unique sources, `49` independent HC sequences) + `51` disjoint class-balanced replay (`37` sequences) = `102` images across **`63` independent driving sequences** (`0` negative empty-label replay).
- **Metrics**: Clean F1 `0.6756 → 0.6996` (**`+0.0240`**), Stressed F1 `0.6244 → 0.6396` (**`+0.0152`**), `21` recovered vs `11` newly broken.
- **Gate**: **`PASS`** on all 6 legacy and expanded checks.

---

## 5. Multi-Generation Learning Findings (`idd-20261202-001352`)

Full 16-node LangGraph run from `idd-p4-kd50` with `multigen_replay_fraction=0.25` ([multigen_result.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase4/parity_audit/multigen_result.json)):

- **Dataset**: `46` new HC + `12` prior-gen `IDD-P4-KD50` HC + `46` clean replay = `104` images across `73` sequences.
- **Metrics**: Clean F1 `0.6960 → 0.7085` (**`+0.0125`**), Stressed F1 `0.6024 → 0.6120` (**`+0.0096`**), `10` recovered vs `8` newly broken (vs `13` recovered / `34` broken in `idd-20261201-234923`).
- **Gate**: `FAIL` only on `stressed_f1_gain` (`0.0096 < 0.01`); all other 5 checks passed. Retaining `idd-p4-kd50` is the correct outcome.

---

## 6. Changes Implemented

- [domains.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/domains.py): Added `negative_replay_fraction` (`0.0` for `idd`, `0.1` for `pcb`) and `multigen_replay_fraction` (`0.25` for `idd`, `0.0` for `pcb`).
- [graph.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/graph.py): Fixed 1-condition-per-source & severity cap (`<=0.85`) when `sequence_diverse=True`, disjoint class-balanced replay, bounded multi-generation prior hard-case replay, and sequence-diversity telemetry in `dataset`.
- [runner.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/runner.py): Allowed `benchmark_id` in `create_run` settings.
- [app.js](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/web/app.js): Updated `Training History` to clearly distinguish pipeline execution status vs candidate promotion/rejection, independent sequence count, KD strategy/telemetry, and run-specific benchmark conditions.
- [run_parity_audit.py](file:///Users/shash/Downloads/5th_el/Perceptron/scripts/run_parity_audit.py): Isolated scratch-DB parity audit runner.

---

## 7. Test Results & Remaining Limitations

- **Test suite**: `.venv_arm64/bin/python -m pytest tests/closed_loop/ -q` — **19/19 passed**.
- **Limitation**: Gen-2 adaptation on an already-adapted model (`idd-p4-kd50`) yields diminishing returns (`+0.0096` vs `+0.0152` from `idd-base`), so Gen-2 runs should only be promoted when they clear the full `+0.01` stressed F1 gate.
