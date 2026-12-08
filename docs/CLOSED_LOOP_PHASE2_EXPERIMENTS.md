# Perceptron — Phase 2: Controlled Experimental Validation and Dual-Domain Closed-Loop Recovery

## 1. Hardware Diagnosis

- **Native host**: macOS Darwin `25.6.0` (`RELEASE_ARM64_T8142`), **Apple M5** (`arm64`), **16.0 GB** unified memory, `sysctl.proc_translated = 0`.
- **Root cause of CPU-only default**: The pre-existing `.venv` was created from `/usr/local/bin/python3.11` (`Mach-O 64-bit executable x86_64`) and ran under Rosetta 2 emulation, so `torch 2.2.2` reported `mps_built=True, mps_available=False`.
- **Resolution**: Established a separate native ARM64 virtual environment [`.venv_arm64`](file:///Users/shash/Downloads/5th_el/Perceptron/.venv_arm64) using `/opt/homebrew/bin/python3.14` (`3.14.10 arm64`) with `torch 2.15.0` (`cp314-macosx_14_0_arm64`), `ultralytics 8.4.224`, and `langgraph 1.2.24`, leaving `.venv` intact.
  - **Sandbox vs unsandboxed note**: macOS `sandbox-exec` blocks Metal/IOKit GPU access (`mps_avail=False` inside sandbox). Outside the sandbox, `torch.backends.mps.is_available()` is `True`.
- **Measured Inference & Training Benchmarks (YOLOv8m, 640px, DeepPCB)**:

| Environment & Device | Inference (20 imgs) | Latency / img | Training (2 ep × 8 imgs, `batch=8`) | Peak Memory | NaN/Inf |
|---|---:|---:|---:|---:|---|
| `.venv` (x86_64 Rosetta CPU) | ~8.56s | 428.4 ms | 15.07s (1 ep) | 1968.5 MiB | No |
| `.venv_arm64` (ARM64 CPU) | 2.29s | 114.5 ms | 6.52s (2.0s/ep) | 879.4 MiB (infer) | No |
| `.venv_arm64` (ARM64 MPS) | **0.64s** | **31.9 ms** | **8.32s** (4.2s ep1 shader compile, **0.6s ep2**) | 1266.0 MiB (infer) / 3774.4 MiB (train) | No |

MPS is **3.6× faster** than ARM64 CPU (and **13.4× faster** than Rosetta CPU) for inference, and **3.3× faster per steady-state epoch** for training with zero numerical failures.

---

## 2. Checkpoint Provenance Audit

Recorded in [environment_manifest.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/environment_manifest.json) (Git checkpoint tag `phase1-validated`, branch `phase2-experiments` at `360e203`):

- **IDD-AW baseline (`iddaw_yolov8m_baseline/weights/best.pt` → `best.pt`, SHA-256 `fd85cedb35d8...`)**:
  - Trained `2026-11-06T16:01:11Z` in Colab (`ultralytics 8.4.203`, 15 epochs, `AdamW lr0=0.000909`, `data=configs/domain2_idd.yaml`).
  - `data/processed/idd_aw` preserves the official IDD-AW `train` (3,430 images) vs `val` (475 images) split with **0 sequence-group overlap**. `idd_base` was never trained on `calibration`, `promotion_val`, `final_test`, or `probe` (though `val` was used for checkpoint selection during the 15-epoch baseline run).
- **DeepPCB baseline (`experiments/domain1_pcb/best_trained_pcb.pt`, SHA-256 `7d4eb168084a...`)**:
  - Trained `2026-09-30T12:04:09+05:30` (`ultralytics 8.4.166`, 5 epochs, `best_fitness=0.25786`, `data=configs/domain1_pcb.yaml`).
  - `data/processed/pcb` was created on Sep 30 by pooling `data/raw/pcb/DeepPCB/{train,valid,test}` into `images/train` (1,200) and `images/val` (300) with **0 image overlap**.
  - **Limitation**: `best_trained_pcb.pt` was not trained on any `images/val` image, **however** `images/val` was used by Ultralytics as the `val` split for `best_fitness` checkpoint selection during that 5-epoch training run, and `data/processed/pcb` mixed raw `DeepPCB/{train,valid,test}` across `train` and `val`.
- **Historical IEEE-PCB checkpoint (`experiments/domain1_pcb/best.pt`, SHA-256 `0db64d5214e8...`)**: Preserved untouched; trained on external `/Users/varshini24/Documents/PCB_IEEE_folder` (`0.0000` recall on DeepPCB).

---

## 3. Frozen Benchmark Definitions

Frozen before training in [experiments/phase2/manifests/](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/manifests):

- **IDD-AW (`phase2-idd-v1`)**: `48` `promotion_val` images (2 sequence groups) × (`clean`, `fog`, `rain`, `low_light`) = **192 images**, severity band `[0.35, 0.85]`, deterministic seeds via `derive_seed("phase2-idd-v1", ...)`.
- **IDD-AW Calibration (`phase2-idd-cal-v1`)**: `48` `calibration` images × (`clean`, `fog`, `rain`, `low_light`) = **192 images**, severity band `[0.35, 0.85]`.
- **DeepPCB (`phase2-pcb-v1`)**: `60` `promotion_val` images (60 board groups) × (`clean`, `blur`, `lighting_variations`, `reflections`) = **240 images**, severity band `[0.35, 0.85]`.

---

## 4. Both Domain Baselines (`IDD-R0` and `PCB-R0`)

Machine-readable outputs: [IDD-R0.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/IDD-R0.json), [PCB-R0.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/PCB-R0.json).

| Baseline | Partition | Images | Objects | TP | FP | FN | Precision | Recall | F1 | Clean mAP@50 / mAP@50:95 | Latency (mean / p95) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IDD-R0** (`idd-base`) | Clean | 48 | 249 | 152 | 49 | 97 | 0.7562 | 0.6104 | 0.6756 | 0.713 / 0.524 | 56.95 / 62.79 ms |
| **IDD-R0** (`idd-base`) | Stressed | 144 | 747 | 420 | 121 | 327 | 0.7763 | 0.5622 | 0.6522 | — | — |
| **PCB-R0** (`pcb-base`) | Clean | 60 | 404 | 371 | 129 | 33 | 0.7420 | 0.9183 | 0.8208 | 0.925 / 0.300 | 33.39 / 35.68 ms |
| **PCB-R0** (`pcb-base`) | Stressed | 180 | 1212 | 984 | 267 | 228 | 0.7866 | 0.8119 | 0.7990 | — | — |

- **IDD-R0 Breakdown**:
  - Conditions: `fog` F1 `0.6526` (`P=0.7853, R=0.5582`), `low_light` F1 `0.6250` (`P=0.7784, R=0.5221`), `rain` F1 `0.6771` (`P=0.7665, R=0.6064`).
  - Stressed per-class recall: `bus=0.9825`, `car=0.8507`, `truck=0.7619`, `motorcycle=0.4701`, `auto_rickshaw=0.4000`, `rider=0.3103`, `person=0.2754`.
  - FP taxonomy (all 192 imgs): `background_hallucination=99`, `class_confusion=33`, `duplicate_detection=22`, `localization_error=16`.
  - Confidence: TP mean `0.7332` (median `0.7748`), FP mean `0.4321` (median `0.3822`).
- **PCB-R0 Breakdown**:
  - Conditions: `blur` F1 `0.7406` (`P=0.9392, R=0.6114`), `lighting_variations` F1 `0.8225` (`P=0.7531, R=0.9059`), `reflections` F1 `0.8190` (`P=0.7390, R=0.9183`).
  - Stressed per-class recall: `pin-hole=0.9095`, `copper=0.8361`, `mousebite=0.8208`, `short=0.7987`, `spur=0.7681`, `open=0.7371`.
  - FP taxonomy (all 240 imgs): `background_hallucination=260`, `duplicate_detection=65`, `class_confusion=47`, `localization_error=24`.
  - Confidence: TP mean `0.7824` (median `0.8304`), FP mean `0.5106` (median `0.4880`).

---

## 5. Precision Calibration Findings (`IDD-CAL`)

Machine-readable output: [IDD-CAL.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/IDD-CAL.json) (192 calibration images, 24 `(conf, nms_iou)` points):

| Operating Point | `conf` | `nms_iou` | TP | FP | FN | Precision | Recall | F1 | Background Halluc. | Duplicates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed Baseline** | 0.25 | 0.45 | 676 | 249 | 1232 | 0.7308 | 0.3543 | 0.4772 | 148 | 24 |
| **Best-F1 Calibrated** | 0.20 | 0.30 | 695 | 293 | 1213 | 0.7034 | 0.3643 | 0.4800 | 162 | 33 |
| **Precision-Constrained** | 0.35 | 0.30 | 622 | 166 | 1286 | **0.7893** | 0.3260 | 0.4614 | **92** | **12** |

- **Key finding**: Raising `conf` from `0.25 -> 0.35` with `nms_iou=0.30` recovers **+0.0585 precision** (`0.7308 -> 0.7893`) purely via operating-point calibration by cutting background hallucinations (`148 -> 92`) and duplicates (`24 -> 12`), at a cost of `-0.0283` recall. Threshold calibration is tracked separately from weight updates.

---

## 6. IDD-AW Experimental Comparisons (`IDD-R1`..`IDD-R4`)

Machine-readable outputs: [IDD-R1.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/IDD-R1.json), [IDD-R2.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/IDD-R2.json), [IDD-R3.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/IDD-R3.json), [IDD-R4.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/IDD-R4.json).

All runs: 10 epochs, `batch=nbs=8`, `SGD`, `lrf=0.1`, `momentum=0.9`, `warmup_epochs=1`, `mps`.

| Run | Composition (HC / Replay / Neg) | Steps | Weight L2 Δ | BN Stat L2 Δ | Clean P / R / F1 (Fixed) | Stressed P / R / F1 (Fixed) | Stressed F1 (Calib 0.20/0.30) | Recov. / Broken | Gate |
|---|---|---:|---:|---:|---|---|---|---:|---|
| **IDD-R0** | Baseline | — | — | — | 0.756 / 0.610 / 0.676 | 0.776 / 0.562 / 0.652 | — | — | — |
| **IDD-R1** | 24 / 24 / 0 (`lr0=0.002, f=10`) | 60 | 0.7957 | 2.2081 | 0.704 / 0.602 / 0.649 | 0.727 / 0.561 / 0.633 | 0.6166 | 26 / 29 | **FAIL** |
| **IDD-R2** | 24 / 48 / 0 (`lr0=0.002, f=10`) | 90 | 0.9261 | 2.2983 | 0.722 / 0.627 / 0.671 | 0.751 / **0.577** / **0.653** | **0.6373** | **43 / 28** | **FAIL** |
| **IDD-R3** | 24 / 48 / 7 (`lr0=0.002, f=10`) | 90 | 0.9210 | 2.2497 | 0.727 / 0.610 / 0.664 | 0.731 / 0.566 / 0.638 | 0.6300 | 39 / 36 | **FAIL** |
| **IDD-R4** | 24 / 48 / 7 (`lr0=0.0005, f=12`) | 90 | 0.3859 | 2.1251 | **0.743** / 0.615 / **0.673** | 0.743 / 0.558 / 0.638 | 0.6313 | 24 / 26 | **FAIL** |

- **Interpretation**: `IDD-R2` (2:1 balanced replay) achieved the strongest recovery (`43` recovered vs `28` newly broken, `+0.015` stressed recall, `+0.016` clean recall), but stressed F1 (`0.6525` vs `0.6522`) did not clear `+0.01` and clean precision dropped `-0.034`. `IDD-R4` best preserved clean precision (`0.7427`, within `0.0135` of `IDD-R0`). All four candidates were **correctly rejected** by the regression gate, so `idd-base` remains current.

---

## 7. DeepPCB Closed-Loop Results (`PCB-R1`..`PCB-R3`)

Machine-readable outputs: [PCB-R1.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/PCB-R1.json), [PCB-R2-R3.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/PCB-R2-R3.json).

- **`PCB-R1` Hard-Case Discovery**: `15` probe images × 6 variants = `90` generated → **`81` verified** (`7` ambiguous filtered).
  - Failure types: `missed_detection=42`, `localization_error=36`, `false_positive=47`, `wrong_class=23`, `duplicate_detection=18`.
  - Defect classes: `mousebite=51`, `spur=38`, `open=35`, `short=23`, `copper=17`, `pin-hole=14`.
- **`PCB-R2` Training**: 30 hard cases + 30 clean replay + 12 calibration val, 10 epochs, `batch=nbs=8`, `SGD lr0=0.002`, `freeze=10`, `80` optimizer steps, `weight_l2_delta=0.7285`, `bn_stat_l2_delta=3.3790`.
- **`PCB-R3` Regression Evaluation**:
  - Clean `promotion_val`: `P 0.7420 → 0.8552`, `R 0.9183 → 0.9356`, `F1 0.8208 → 0.8936`, `mAP@50 0.925 → 0.9517`, **`mAP@50:95 0.300 → 0.450`**.
  - Stressed `promotion_val`: `P 0.7866 → 0.8668`, `R 0.8119 → 0.9018`, `F1 0.7990 → 0.8839` (**`+0.0849`**).
  - Recovery: **`143` of `261` (54.8%)** previously failed cases recovered vs `27` newly broken.
  - Gate: **PASS** (both legacy and expanded policies).

---

## 8. Regression-Gate Outcomes Summary

- **IDD-AW (`IDD-R1..R4`)**: All **FAIL** on both legacy and expanded gates (`idd-base` retained).
- **DeepPCB (`PCB-R2-R3`)**: **PASS** on both legacy and expanded gates (`pcb-pcb-r2` promoted).

---

## 9. Runtime and Resource Consumption

Logged in [jobs.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/jobs.json):

| Job ID | Status | Runtime (s) | Peak Memory (MiB) |
|---|---|---:|---:|
| `IDD-R0` | completed | 19.41 | — |
| `PCB-R0` | completed | 10.73 | — |
| `IDD-CAL` | completed | 76.40 | — |
| `IDD-R1` | completed | 135.18 | 1159.77 |
| `IDD-R2` | completed | 177.10 | 1175.42 |
| `IDD-R3` | completed | 179.67 | 1187.33 |
| `IDD-R4` | completed | 179.58 | 1187.33 |
| `PCB-R1` | completed | 8.52 | — |
| `PCB-R2-R3` | completed | 125.16 | 1569.45 |
| `DASHBOARD-E2E` | completed | 61.27 | — |
| `FINAL-TEST` | completed | 158.77 | — |

---

## 10. Final-Test Results (`final_test` Partition)

Machine-readable output: [FINAL-TEST.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/FINAL-TEST.json).

- **DeepPCB (`pcb-base` vs `pcb-pcb-r2`, 45 independent board groups, 500 bootstrap resamples)**:
  - Clean: `P 0.7282 → 0.8625`, `R 0.8847 → 0.9377`, `F1 0.7989 → 0.8985` (**`+0.0996`**).
  - Stressed: `P 0.7727 → 0.8714`, `R 0.7695 → 0.8723`, `F1 0.7711 → 0.8718` (**`+0.1007`**).
  - Group bootstrap 95% CI: `F1 diff = +0.0992 [0.0694, 0.1296]`, `Recall diff = +0.0896 [0.0613, 0.1171]`, `Precision diff = +0.1080 [0.0691, 0.1460]`.
- **IDD-AW (`idd-base` retained by gate; diagnostic comparison vs `idd-idd-r2`, 2 sequence groups)**:
  - Fixed (`0.25 / 0.45`): Clean `F1 0.5855 → 0.5805`, Stressed `F1 0.4820 → 0.4869` (`R +0.0102, P -0.0209`).
  - Calibrated (`0.20 / 0.30`): Stressed `F1 0.4844 → 0.4845`.
  - Group bootstrap 95% CI (2 groups): `F1 diff = +0.0013 [-0.0016, +0.0028]`.

---

## 11. Dashboard Validation (`DASHBOARD-E2E`)

Machine-readable output: [DASHBOARD-E2E.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics/DASHBOARD-E2E.json), persisted in [perceptron.db](file:///Users/shash/Downloads/5th_el/Perceptron/artifacts/closed_loop/perceptron.db):

- **IDD-AW E2E Run (`idd-20261201-214407`)**: `status=completed`, `n_verified=9`, `gate_status=FAIL`, `current_model_after=idd-base` (verified rejected candidate does not replace `idd-base`).
- **DeepPCB E2E Run (`pcb-20261201-214442`)**: `status=completed`, `n_verified=10`, `gate_status=PASS`, `current_model_after=pcb-pcb-20261201-214442`.
- Verified `server.route("GET", "/api/overview")` and `server.route("GET", "/api/runs")` return both persisted runs and updated model states.

---

## 12. Remaining Limitations and Negative Findings

1. **IDD-AW closed-loop retraining did not pass the promotion gate**: Single-probe 24-case fine-tuning (`IDD-R1..R4`) improved recall/recovery in `IDD-R2` (`43` recovered vs `28` broken), but did not yield a `>= +0.01` stressed F1 gain without precision trade-off. Larger multi-probe hard-case batches or class-balanced focal/hard-negative mining are needed for IDD-AW.
2. **IDD-AW `val` sequence-group count**: `promotion_val` and `final_test` each contain only `2` independent driving sequence groups, limiting bootstrap CI statistical power on IDD-AW.
3. **DeepPCB baseline split provenance**: `best_trained_pcb.pt` used `data/processed/pcb/images/val` for checkpoint selection during its original 5-epoch training run, and `data/processed/pcb` pooled `DeepPCB/{train,valid,test}` across `train` and `val`.
4. **Sandbox Metal restriction**: Apple M5 MPS works reliably in `.venv_arm64` outside the sandbox (`31.9 ms/img` infer, `0.6s/epoch` train), while sandboxed execution falls back to ARM64 CPU (`114.5 ms/img`).

---

## Reproducible Execution Commands

```bash
# 1. Verify closed-loop test suite in native ARM64 environment
.venv_arm64/bin/python -m pytest tests/closed_loop/ -q

# 2. Run all Phase 2 stages durably (resumes/skips validated completed jobs)
.venv_arm64/bin/python -u scripts/run_phase2.py all --device mps

# 3. Start dashboard server using native ARM64 + MPS
.venv_arm64/bin/python -m src.closed_loop serve --device mps
```
