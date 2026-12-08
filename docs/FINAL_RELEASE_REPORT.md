# Perceptron — Final Release Report (`rc-phase4-final`)

## 1. Release Status & Summary

- **Branch**: `phase2-experiments` (tags `rc-phase4-final` and `rc-prod-parity`; `main` untouched at `c99a4c3`).
- **Active Registered Models** ([perceptron.db](file:///Users/shash/Downloads/5th_el/Perceptron/artifacts/closed_loop/perceptron.db)):
  - **Autonomous Driving (`idd`)**: `idd-p4-kd50` (`promoted`, SHA-256 `a133d1bcc8fb...`, parent/rollback target `idd-base`).
  - **PCB Inspection (`pcb`)**: `pcb-pcb-20261201-214442` (`promoted`, SHA-256 `7d4eb168...` parent `pcb-base`), distinct from standalone research `pcb-pcb-r2` (`PCB-R2-R3`).
- **Additional Reliability Docs**: [RESEARCH_APPLICATION_PARITY_AUDIT.md](file:///Users/shash/Downloads/5th_el/Perceptron/docs/RESEARCH_APPLICATION_PARITY_AUDIT.md), [TRAINING_DATA_READINESS_POLICY.md](file:///Users/shash/Downloads/5th_el/Perceptron/docs/TRAINING_DATA_READINESS_POLICY.md), [MULTI_GENERATION_LEARNING.md](file:///Users/shash/Downloads/5th_el/Perceptron/docs/MULTI_GENERATION_LEARNING.md).

### Track Separation (Research vs Reproduction vs Autonomous Orchestrated vs Multi-Gen)

| Category | Run / ID | Domain | Parent | Clean F1 | Stressed F1 | Gate |
|---|---|---|---|---:|---:|---|
| Standalone Research | `IDD-P4-KD50` | `idd` | `idd-base` (Gen 1) | 0.6960 | 0.6677 | **PASS** |
| Controlled Reproduction | `idd-repro-kd50` | `idd` | `idd-base` (Gen 1) | 0.6960 | 0.6677 | **PASS** (0.0 L2 Δ) |
| Autonomous Orchestrated (Scratch) | `idd-20261202-001000` | `idd` | `idd-base` (Gen 1) | 0.6996 | 0.6396 | **PASS** |
| Multi-Gen Orchestrated (Scratch) | `idd-20261202-001352` | `idd` | `idd-p4-kd50` (Gen 2) | 0.7085 | 0.6120 | FAIL (`+0.0096 < 0.01`) |
| Standalone Research | `PCB-R2-R3` (`pcb-pcb-r2`) | `pcb` | `pcb-base` (Gen 1) | 0.8936 | 0.8839 | **PASS** |
| Autonomous Orchestrated (Live DB) | `pcb-20261201-214442` | `pcb` | `pcb-base` (Gen 1) | — | — | **PASS** (promoted) |
- **Hardware Execution**: Native ARM64 `.venv_arm64` (`Python 3.14.10`, `torch 2.15.0`) with Apple M5 MPS (`31.9 ms/img` inference, `0.6s/epoch` steady-state training).

---

## 2. Consolidated Experimental Results (Phases 1–4)

| Phase / Run | Domain | Strategy / Budget | Clean P / R / F1 | Stressed P / R / F1 | Recov. / Broken | Gate |
|---|---|---|---:|---:|---:|---|
| **IDD-R0** | `idd` | Baseline (`idd-base`) | 0.7562 / 0.6104 / 0.6756 | 0.7763 / 0.5622 / 0.6522 | — | BASE |
| **IDD-R1** | `idd` | 24 HC (5 probes) / 24 replay, `lr0=2e-3` | 0.7042 / 0.6024 / 0.6494 | 0.7274 / 0.5609 / 0.6334 | 26 / 29 | FAIL |
| **IDD-R2** | `idd` | 24 HC / 48 replay, `lr0=2e-3` | 0.7222 / 0.6265 / 0.6710 | 0.7509 / 0.5770 / 0.6525 | 43 / 28 | FAIL |
| **IDD-R3** | `idd` | 24 HC / 48+7neg replay, `lr0=2e-3` | 0.7273 / 0.6104 / 0.6638 | 0.7306 / 0.5663 / 0.6380 | 39 / 36 | FAIL |
| **IDD-R4** | `idd` | 24 HC / 48+7neg, `lr0=5e-4, f=12` | 0.7427 / 0.6145 / 0.6725 | 0.7433 / 0.5582 / 0.6376 | 24 / 26 | FAIL |
| **IDD-P3-1..4** | `idd` | 20 HC (6 seq) / 48 bal replay | 0.701–0.730 / 0.619–0.631 / 0.660–0.677 | 0.713–0.744 / 0.570–0.578 / 0.639–0.646 | 26–40 / 17–25 | FAIL |
| **IDD-P4-S25** | `idd` | 25 HC (25 seq) / 25 bal, `lr0=1e-3` | 0.7299 / 0.6185 / 0.6696 | 0.7448 / 0.5743 / 0.6485 | 31 / 20 | FAIL |
| **IDD-P4-S50** | `idd` | 50 HC (50 seq) / 50 bal, `lr0=1e-3` | 0.7573 / 0.6265 / 0.6857 | 0.7616 / 0.5944 / 0.6677 | 43 / 15 | **PASS** |
| **IDD-P4-S100** | `idd` | 100 HC (100 seq) / 100 bal, `lr0=1e-3` | 0.7561 / 0.6225 / 0.6828 | 0.7790 / 0.5850 / 0.6682 | 39 / 19 | **PASS** |
| **IDD-P4-KD50** | `idd` | **50 HC (50 seq) / 50 bal + KD (`w=0.5`)** | **0.7707 / 0.6345 / 0.6960** | **0.7638 / 0.5930 / 0.6677** | **43 / 14** | **PASS** |
| **IDD-P4-KD100** | `idd` | 100 HC (100 seq) / 100 bal + KD (`w=0.5`) | 0.7346 / 0.6225 / 0.6739 | 0.7668 / 0.5810 / 0.6611 | 39 / 22 | FAIL |
| **PCB-R0** | `pcb` | Baseline (`best_trained_pcb.pt`) | 0.7420 / 0.9183 / 0.8208 | 0.7866 / 0.8119 / 0.7990 | — | BASE |
| **PCB-R2-R3** | `pcb` | 30 HC / 30 replay, `lr0=2e-3, f=10` | **0.8552 / 0.9356 / 0.8936** | **0.8668 / 0.9018 / 0.8839** | **143 / 27** | **PASS** |

- **DeepPCB `final_test` (45 independent boards)**: `pcb-pcb-r2` improved stressed F1 `0.7711 → 0.8718` (`+0.1007`, 95% group-bootstrap CI `[+0.0694, +0.1296]`).
- **IDD-AW Confirmation (`IDD-P4-CONFIRM`, 3 untouched `val/` sequences: `FOG_69`, `LOWLIGHT_153`, `SNOW_199`, 172 items)**: `IDD-P4-KD50` improved stressed F1 `0.6466 → 0.6597` (`+0.0131`, 95% CI `[-0.0122, +0.0332]`) and stressed recall `0.5170 → 0.5346` (`+0.0176`, 95% CI `[+0.0083, +0.0385]`), while preserving clean F1 (`0.7231 → 0.7238`).

---

## 3. Research Integrity & Limitations

1. **Confirmation Independence & Sample Size**: The 3 IDD-AW confirmation sequences (`FOG_69`, `LOWLIGHT_153`, `SNOW_199`) were never used in Phase 4 training, calibration, or `KD50` selection (confirmed by file timestamps: `IDD-P4-KD50` completed before `IDD-P4-CONFIRM`). However, only 3 independent `val/` sequences remained unused, and experiments used a single seed (`seed=42`).
2. **Recall CI vs F1 CI**: On `IDD-P4-CONFIRM`, the 95% group-bootstrap CI for stressed **recall** difference (`[+0.0083, +0.0385]`) is strictly positive, whereas the stressed **F1** CI (`[-0.0122, +0.0332]`) spans zero due to the 3-sequence sample size.
3. **KD vs S50 Comparison**: `IDD-P4-KD50` outperformed `IDD-P4-S50` on clean F1 (`0.6960` vs `0.6857`) and had fewer newly broken cases (`14` vs `15`), but without repeated-seed runs we do not claim statistical superiority of `KD50` over `S50`.
4. **Historical Checkpoint Provenance**: Both `idd-base` and `best_trained_pcb.pt` used their respective `val` splits for Ultralytics `best_fitness` checkpoint selection during initial baseline training, and `data/processed/pcb` pooled `DeepPCB/{train,valid,test}` across `train` and `val`.

---

## 4. Artifact Restoration Instructions (Git-Ignored Files)

`*.pt`, `data/`, and `artifacts/` are gitignored:
1. **Datasets**: Ensure `data/processed/idd_aw` and `data/processed/pcb` exist (or run `python -m src.closed_loop prepare-pcb` from `data/raw/pcb/DeepPCB_public`).
2. **Base Checkpoints**: Place `best.pt` (`iddaw_yolov8m_baseline/weights/best.pt`, SHA-256 `fd85cedb35d8...`) and `experiments/domain1_pcb/best_trained_pcb.pt` (SHA-256 `7d4eb168084a...`) in the workspace.
3. **Database & Models**: `artifacts/closed_loop/perceptron.db` stores registered models (`idd-p4-kd50`, `pcb-pcb-20261201-214442`) and replayable runs.

---

## 5. Validation Results & Launch Commands

- **Closed-loop test suite (`.venv_arm64/bin/python -m pytest tests/closed_loop/ -q`)**: **19/19 passed** on Apple M5 MPS.
- **Live HTTP & MPS API verification**: Verified `/`, `/app.js`, `/api/overview`, `/api/runs`, `/api/research-experiments`, `/api/hard-cases`, and live MPS `/api/predict` on both `idd-p4-kd50` and `pcb-pcb-20261201-214442` (all HTTP 200).
- **Browser DevTools note**: Automated Chrome DevTools connection (`chrome_devtools` MCP) was blocked because Chrome remote debugging (`DevToolsActivePort`) was not enabled on the host; all server endpoints and static assets were verified directly via HTTP.

```bash
# Launch Perceptron dashboard with Apple M5 MPS
.venv_arm64/bin/python -m src.closed_loop serve --host 127.0.0.1 --port 8600 --device mps

# Run full closed-loop test suite
.venv_arm64/bin/python -m pytest tests/closed_loop/ -q
```
