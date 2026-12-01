# Perceptron — Phase 4: Continual Learning and IDD-AW Robustness Recovery

## 1. Eligible Learning Capacity Audit

Auditing `partitions("idd")` revealed why Phases 2–3 plateaued:

| Partition | Images (Non-empty) | Independent Sequences | Weather Breakdown |
|---|---:|---:|---|
| `train` | 3,430 (3,258) | 143 | `FOG=1033, LOWLIGHT=684, RAIN=1062, SNOW=651` |
| `probe` | 106 (106) | 6 | `FOG=41, LOWLIGHT=50, RAIN=15` |
| `calibration` | 147 (147) | 5 | `LOWLIGHT=49, RAIN=98` |
| `promotion_val` | 123 (104) | 5 | `FOG=113, LOWLIGHT=1, SNOW=9` |
| `final_test` | 99 (99) | 2 | `RAIN=7, SNOW=92` |

- Phases 2–3 mined hard cases solely from `probe` (6 sequences), capping diversity at 5–6 unique frames. Combining eligible `train` + `probe` provides **149 independent driving sequences**, completely disjoint from `calibration`, `promotion_val`, and `final_test`.

---

## 2. Knowledge-Preserving Continual Learning Implementation

Implemented in [continual.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/continual.py) and tested in [test_phase4_continual.py](file:///Users/shash/Downloads/5th_el/Perceptron/tests/closed_loop/test_phase4_continual.py):

- **Teacher**: Frozen `idd-base` (`iddaw_yolov8m_baseline/weights/best.pt`) in `.eval()` mode with `requires_grad_(False)` and `torch.no_grad()`.
- **Student**: Trainable candidate initialized from `idd-base`, trained with `SGD` (`lr0=0.001, lrf=0.1, momentum=0.9, warmup_epochs=1, batch=nbs=8, freeze=10`).
- **Confidence-Gated Selective KD (`compute_kd_loss`)**:
  - Hooks Ultralytics `DetectionModel` raw head outputs (`scores [B, 7, 8400]`, `boxes [B, 64, 8400]`).
  - Applied **only** to `replay_` images containing ground-truth objects (`kd_weight=0.5`); **never** applied to `hc_` hard cases (so the teacher cannot block fixing verified failures) or empty-label background images.
  - Masks out low-confidence teacher anchors (`sigmoid(t_scores).max(dim=1) < 0.35`).
- **16 GB Apple M5 MPS Memory Benchmark**: 1-epoch smoke test (`batch=8`, Teacher + Student) used `4.4 GB` GPU memory (`1050.3 MiB` host RSS), `4.19s`, `kd_loss=0.12436` across `18` confident anchors.

---

## 3. Controlled Scaling & KD Comparison (`promotion_val`, `phase2-idd-v1`)

All runs share common parent `idd-base` (`IDD-R0`), 10 epochs, `batch=nbs=8`, `SGD lr0=0.001`, `freeze=10`, Apple M5 MPS, and class-balanced clean replay disjoint from hard-case sources.

| Run | HC / Replay (Seqs) | KD | Steps | Clean P / R / F1 | Stressed P / R / F1 | Clean mAP@50 / 50:95 | `bus` Recall | Recov. / Broken | Peak MiB | Time (s) | Gate |
|---|---|---:|---:|---|---|---|---|---:|---:|---:|---|
| **IDD-R0** | Baseline | — | — | 0.7562 / 0.6104 / 0.6756 | 0.7763 / 0.5622 / 0.6522 | 0.713 / 0.524 | 0.9825 | — | — | — | BASE |
| **IDD-P4-S25** | 25 / 25 (25 seq) | 0.0 | 70 | 0.7299 / 0.6185 / 0.6696 | 0.7448 / 0.5743 / 0.6485 | 0.7164 / 0.5379 | 0.9123 | 31 / 20 | 1344.4 | 46.97 | **FAIL** |
| **IDD-P4-S50** | 50 / 50 (50 seq) | 0.0 | 130 | 0.7573 / 0.6265 / 0.6857 | 0.7616 / **0.5944** / 0.6677 | **0.7205 / 0.5429** | **0.9825** | 43 / 15 | 1344.4 | 106.03 | **PASS** |
| **IDD-P4-S100** | 100 / 100 (100 seq) | 0.0 | 250 | 0.7561 / 0.6225 / 0.6828 | **0.7790** / 0.5850 / **0.6682** | 0.7129 / 0.5387 | 0.9649 | 39 / 19 | 1448.3 | 260.74 | **PASS** |
| **IDD-P4-KD50** | 50 / 50 (50 seq) | 0.5 | 130 | **0.7707 / 0.6345 / 0.6960** | 0.7638 / 0.5930 / 0.6677 | 0.7201 / 0.5401 | **0.9825** | **43 / 14** | 2083.8 | 180.01 | **PASS** |
| **IDD-P4-KD100** | 100 / 100 (100 seq) | 0.5 | 250 | 0.7346 / 0.6225 / 0.6739 | 0.7668 / 0.5810 / 0.6611 | 0.7175 / 0.5427 | 0.9649 | 39 / 22 | 2631.1 | 356.19 | **FAIL** |

- **Calibrated Track (from `calibration` sweep)**: `IDD-P4-KD50` at `(conf=0.30, nms_iou=0.45)` reached stressed `P=0.8082, R=0.5810, F1=0.6760` (`IDD-P4-S50` at `0.35/0.45` reached `P=0.8353, R=0.5636, F1=0.6731`).
- **Key Takeaways**:
  1. **Sequence diversity was the primary bottleneck**: Scaling from 25 to 50 independent sequences (`S25 → S50`) flipped the regression gate from `FAIL` (`-0.0036` stressed F1) to `PASS` (`+0.0155` stressed F1, `bus` recall `0.9123 → 0.9825`).
  2. **KD vs Standard Fine-Tuning (50/50)**: On the identical 50-sequence dataset, `IDD-P4-KD50` improved clean F1 (`0.6857 → 0.6960`), clean precision (`0.7573 → 0.7707`), clean recall (`0.6265 → 0.6345`), and reduced newly broken cases (`15 → 14`) and class confusion (`46 → 43`).
  3. **Stopping Criterion Met**: Because `IDD-P4-S50`, `IDD-P4-S100`, and `IDD-P4-KD50` satisfied every legacy and expanded regression-gate requirement, Task 4 (paired clean–stressed learning) was not required.

---

## 4. Independent Confirmation Check (`IDD-P4-CONFIRM.json`)

Evaluated `idd-base` vs `idd-idd-p4-kd50` on the **43 previously unused `promotion_val` images** across **3 untouched `val/` driving sequences** (`FOG_69`, `LOWLIGHT_153`, `SNOW_199`; 172 clean + stressed items):

- **Clean**: `P 0.8319 → 0.8337`, `R 0.6395 → 0.6395`, `F1 0.7231 → 0.7238` (`+0.0007`).
- **Stressed**: `P 0.8628 → 0.8612`, `R 0.5170 → 0.5346` (**`+0.0176`**), `F1 0.6466 → 0.6597` (**`+0.0131`**).
- **Group bootstrap 95% CI (3 sequences, 500 resamples)**: `Recall diff = +0.0192 [+0.0083, +0.0385]`, `F1 diff = +0.0130 [-0.0122, +0.0332]`.

---

## 5. Limitations & Reproducible Commands

- **Limitation**: `IDD-P4-KD100` (`250` steps, `kd_weight=0.5`) slightly over-regularized stressed F1 (`+0.0089` vs `+0.01` gate), whereas `IDD-P4-S100` (`kd_weight=0.0`) passed (`+0.0160`).
- **Confirmation sample size**: Only 3 independent `val/` sequences remained unused in `promotion_val` (`phase2-idd-v1` had used 2, `final_test` had 2, `calibration` had 5).

```bash
# Run all closed-loop + Phase 4 KD tests on MPS
.venv_arm64/bin/python -m pytest tests/closed_loop/ -q

# Reproduce Phase 4 scaling + KD experiments
.venv_arm64/bin/python -u scripts/run_phase4.py --device mps
```
