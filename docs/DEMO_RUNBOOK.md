# Perceptron — Demonstration & Reproduction Runbook

## 1. Environment & Launch (Native ARM64 + Apple M5 MPS)

Use the native ARM64 environment [`.venv_arm64`](file:///Users/shash/Downloads/5th_el/Perceptron/.venv_arm64) so PyTorch `2.15.0` uses Apple M5 MPS (`31.9 ms/img` inference, `0.6s/epoch` steady-state training):

```bash
# Launch the web dashboard on http://127.0.0.1:8600 with MPS
.venv_arm64/bin/python -m src.closed_loop serve --device mps
```

## 2. Deterministic Replay Walkthrough (Zero Training Required)

The persisted SQLite database [perceptron.db](file:///Users/shash/Downloads/5th_el/Perceptron/artifacts/closed_loop/perceptron.db) contains two real end-to-end LangGraph runs:

1. **Overview & Model Registry (`Test Lab` / `Training History`)**:
   - **Autonomous driving (`idd`)**: Current active model is `idd-p4-kd50` (`promoted`, parent/rollback target `idd-base`). Orchestrated run `idd-20261201-214407` shows **Gate FAIL** (`idd-idd-20261201-214407` marked `rejected`).
   - **PCB inspection (`pcb`)**: Current active model is `pcb-pcb-20261201-214442` (`promoted`, parent/rollback target `pcb-base`). Orchestrated run `pcb-20261201-214442` shows **Gate PASS** (`10` verified hard cases).
   - **Standalone Research Experiments (Phases 2–4)**: Displayed in `Training History` via `/api/research-experiments`, clearly separated from orchestrated LangGraph runs.
2. **Single-Pass Prediction (`02 — Single pass`)**:
   - Select any `probe` image, choose `pcb-base` vs `pcb-pcb-20261201-214442` (or `idd-base`), apply a condition (`blur`, `fog`, `rain`, `low_light`), and inspect real-time MPS predictions and per-object scoring.
3. **Hard Cases (`Hard Cases` tab)**:
   - Browse the verified hard-case archive with `source_image`, `condition`, `severity`, `seed`, `sha256`, and before/after predictions.

## 3. Optional Live Closed-Loop Run

From the `03 — Closed-loop perception agent` panel:
1. Pick a `probe` image and click **Run closed-loop agent**.
2. Inspect the live 16-node LangGraph execution and progress events.
3. At **Human approval**, review the verified hard cases and approve/reject to trigger controlled SGD fine-tuning on MPS and automatic regression-gate evaluation.

## 4. Reproducing All Tests & Experimental Suites

```bash
# Closed-loop unit + integration tests (17 passed in ~13s on MPS)
.venv_arm64/bin/python -m pytest tests/closed_loop/ -q

# Durable Phase 2 runner (baselines, calibration, IDD-R1..R4, PCB-R1..R3, dashboard E2E, final test)
.venv_arm64/bin/python -u scripts/run_phase2.py all --device mps

# Phase 3 bounded IDD-AW recovery experiments (IDD-P3-1..4)
.venv_arm64/bin/python -u scripts/run_phase3.py
```
