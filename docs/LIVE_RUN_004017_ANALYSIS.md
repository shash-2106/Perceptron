# Live Run `idd-20261202-004017` Failure Diagnosis

## 1. Actual Configuration & Process Verification

- **Server Process**: `PID 29073` (`/opt/homebrew/Cellar/python@3.14/3.14.10/Frameworks/Python.framework/Versions/3.14/Resources/Python -m src.closed_loop serve`, started `2026-12-02 00:40:08 +0530`) — **confirmed running native ARM64 on commit `894e029` (`rc-prod-parity`)**, after all parity and readiness fixes were committed.
- **Verified Execution in `idd-20261202-004017`**:
  - `parent_model = "idd-p4-kd50"`, `device = "mps"`, `optimizer = "SGD"`, `lr0 = 0.001`, `batch = nbs = 8`, `freeze = 10`, `epochs = 10`, `optimizer_steps = 130`, `runtime = 144.4s`, `peak_memory_mb = 1003.9 MiB`.
  - `sequence_diverse = True`, `class_balanced_replay = True`, `negative_replay_fraction = 0.0`, `multigen_replay_fraction = 0.25`.
  - `kd_enabled = True`, `kd_weight = 0.5`, `kd_conf_thresh = 0.35`, `kd_loss`: `0.0879 → 0.1007` across `~2,195` confident anchors/epoch.
  - `readiness.status = "PASS"` (`46` HC sequences, `58` total sequences, `0` empty labels).
  - **Outcome**: Clean F1 `0.6960 → 0.6960` (zero clean degradation), Stressed F1 `0.6335 → 0.6360` (`+0.0025`, stressed precision `0.7466 → 0.7692`), Recovered `15`, Newly broken `19` → **Gate `FAIL`** (`idd-p4-kd50` preserved).

---

## 2. Four-Dataset Comparison

| Dataset | Total / HC / Replay | Empty Labels | Replay Seqs | `person` (3) | `bus` (4) | `truck` (5) | `auto` (6) | Steps | Stressed F1 Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **IDD-P4-KD50** (Gen 1) | 100 / 50 / 50 | 0 | 32 | 230 | 30 | 49 | 36 | 130 | `+0.0155` (**PASS**) |
| **Auto-Gen1 (`001000`)** | 102 / 51 / 51 | 0 | 37 | 281 | 10 | 22 | 27 | 130 | `+0.0152` (**PASS**) |
| **Multigen-Parity (`001352`)** | 104 / 58 / 46 | 0 | 36 | 308 | 13 | 26 | 20 | 140 | `+0.0096` (FAIL) |
| **Live-Website (`004017`)** | 101 / 56 / 45 | 0 | 32 | **122** | **9** | **17** | 22 | 130 | `+0.0025` (FAIL) |

---

## 3. Newly Broken Case Analysis (`19` cases)

- **By error type**: `missed_detection = 12`, `wrong_class = 6`, `localization_error = 1`, `duplicate_detection = 0`, `background_hallucination = 0`.
- **By class**: `person = 8`, `truck = 4` (all `wrong_class` in `FOG_56_00000003/04`), `car = 3`, `motorcycle = 2`, `bus = 1`, `rider = 1`.
- **By condition**: `fog = 8`, `low_light = 7`, `clean = 4`.
- **By sequence**: `FOG_105 = 15`, `FOG_56 = 4`.
- **Observability**: Checked `heldout_manifest.json` (`severity = 0.279–0.535`, `ambiguous_annotations = 0`): none of the 19 cases were unobservable/over-corrupted; they were genuine `person` recall and `truck` classification regressions.

---

## 4. Historical Replay Audit & Confirmed Defects

1. **Confirmed Defect 1 — `selected` hard-case severity not capped**: `generate_hard_cases` capped `related` severities at `0.85`, but `selected` probe variants still reached `severity = 1.0` (`severity min/max = 0.25..1.0` in `004017`). **Fixed** in [graph.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/graph.py).
2. **Confirmed Defect 2 — Multi-gen replay pulled from rejected runs**: `prepare_dataset` queried `store.hard_cases(domain="idd", approval="approved")` without filtering by `model_after` or `promoted` run status, so `004017` sampled `11` cases from the **failed** `234923` run instead of prioritizing previously recovered/promoted cases. **Fixed** in [graph.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/graph.py) (prioritizes `model_after == parent_model` or `promoted` runs while keeping rejected-run cases in SQLite for manual/future use).
3. **Class representation gap**: `004017` had roughly half the `person` (`122` vs `230–308`), `bus` (`9` vs `30`), and `truck` (`17` vs `49`) boxes of `IDD-P4-KD50`.

---

## 5. Scientific Justification for Further Training

- **Recommendation**: **Do NOT launch another Gen-2 training run right now.** `idd-p4-kd50` is already promoted and validated on both `promotion_val` (`0.6677`) and untouched `IDD-P4-CONFIRM` (`0.6597`). Across both `001352` (`+0.0096`) and `004017` (`+0.0025`), Gen-2 fine-tuning on top of an already-adapted model shows diminishing returns near the `+0.01` gate. Retaining `idd-p4-kd50` is the scientifically sound closure.
