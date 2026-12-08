# Perceptron — Closed-Loop Reliability Remediation, Phase 1

## 1. Current Repository State

- **Branch & HEAD**: `main` tracking `origin/main` at commit `c99a4c3` (`10% improvement on previous agentic stress testing benchmark (changed default epochs,eval gateway)`), preceded by `b29dee3` (`add website redesign + langgraph pipeline for orchestration and doing structured retraining`).
- **Pre-existing untracked files**: `experiments/domain1_pcb/baseline.json` and `experiments/domain2_driving/baseline.json` (both from Nov 9, 2026).
- **Local closed-loop DB**: `artifacts/closed_loop/perceptron.db` was not present on disk at the start of Phase 1 (the `artifacts/closed_loop/` directory did not exist yet; `artifacts/dashboard_campaigns/` and `artifacts/closed_loop_test/` were present).
- **Host & runtime**: macOS Darwin `arm64` on **Apple M5** with **16.0 GB** unified memory; however, `.venv/bin/python` (`Python 3.11.15`, `torch 2.2.2`, `ultralytics 8.4.203`) runs as `x86_64` under Rosetta emulation, so `torch.backends.mps.is_built()` is `True` while `torch.backends.mps.is_available()` is `False` and `torch.cuda.is_available()` is `False`.

---

## 2. Verified Existing Fixes

Inspected `src/closed_loop/training.py`, `src/closed_loop/domains.py`, `src/closed_loop/evaluation.py`, and `src/closed_loop/graph.py` against commit `c99a4c3`:

- `src/closed_loop/training.py`:
  - Sets `nbs=batch` so Ultralytics performs an optimizer step per batch rather than accumulating to nominal batch 64.
  - Uses explicit `optimizer="SGD"`, `lr0=lr0`, `lrf=0.1`, `momentum=0.9`, `warmup_epochs=1`, `mosaic=0.0`, `close_mosaic=0`.
  - Supports `freeze=freeze or None` to freeze backbone layers.
- `src/closed_loop/domains.py`:
  - Defaults updated to `epochs=10`, `batch=8`, `freeze=10`, `lr0=0.002`, `replay_ratio=1.0`, `max_conditions=2`.
- `src/closed_loop/evaluation.py`:
  - `GATE` enforces `min_stressed_f1_gain=0.01`, `max_clean_recall_drop=0.02`, `max_clean_precision_drop=0.03`, and `recovered > newly_broken`.

---

## 3. Root Causes and Supporting Evidence

1. **DeepPCB zero-recall discrepancy**:
   - `src/closed_loop/domains.py` previously pointed `pcb.base_checkpoint` to `experiments/domain1_pcb/best.pt` (YOLOv8s, 21.48 MB, SHA-256 `0db64d5214e839711349771889aa1f1a3909e3efffe3e5e8755a2a382ad4de83`), whose embedded `train_args` show it was trained on `/Users/varshini24/Documents/PCB_IEEE_folder/runs/yolov8s_standard/data.yaml` (a different RGB PCB dataset with `4: Missing-hole, 5: Copper`). On 20 DeepPCB `heldout` images (132 GT objects), `best.pt` produced 5 predictions and **0.0000 recall** (`tp_exact=0`, `tp_any_class=0`).
   - Meanwhile, a genuine DeepPCB-trained YOLOv8m checkpoint **exists locally** at `experiments/domain1_pcb/best_trained_pcb.pt` (197.8 MB, SHA-256 `7d4eb168084a1acace29c842019eb0bc5c3820cfb1be0beff79f2365d21e0f82`, matching `experiments/domain1_pcb/baseline.json` from Nov 9 which reported `mAP50=0.8649`, `recall=0.8310`, `precision=0.8834`).
   - Furthermore, `configs/domain1_pcb.yaml` listed `4: Missing-hole, 5: Copper`, whereas `data/raw/pcb/DeepPCB/Class.txt` and `data/processed/pcb/labels/` use `0: open, 1: short, 2: mousebite, 3: spur, 4: copper, 5: pin-hole` — matching `best_trained_pcb.pt`'s `model.names`.

2. **Symlink path resolution bug in `src/closed_loop/domains.py`**:
   - Both `data/processed/pcb/images/val` and `data/processed/idd_aw/images/val` contain symlinks to `data/raw/...`.
   - `relpath()` previously called `Path(path).resolve()`, turning `data/processed/pcb/images/val/01_PCB__1002.jpg` into `data/raw/pcb/DeepPCB/train/images/01_PCB__1002.jpg`, causing `abspath(image) in pools(domain)["probe"]` to fail (`test_full_loop_pcb_approval_retrain_gate` failed before our fix).

3. **Sequential-frame leakage in IDD-AW `val` splitting**:
   - `domains.py` previously split `val` into `heldout` and `probe` by SHA-1 of filename. In IDD-AW, `val` contains consecutive video frames from the same driving sequence (e.g. `FOG_105_00000000.png`, `FOG_105_00000001.png`). Auditing the old split showed **16 of 17** sequence groups overlapped between `heldout` and `probe`.

4. **Hardcoded CPU execution & missing OOM/memory telemetry**:
   - `training.py` hardcoded `device="cpu"` and `perception.py` hardcoded `device="cpu"`, with no device propagation, peak memory tracking, optimizer step counting, or OOM recovery.

5. **Validation-set aliasing & precision-blind hard-case selection**:
   - `training.write_dataset()` previously wrote `val: images/train` in `data.yaml`.
   - `graph.py` (`evaluate_generated`, `verify_failures`) only treated object-level errors (`objects[i]["status"] != "correct"`) as failures, ignoring pure false-positive / background-hallucination failures (`fp > 0`) when all GT objects were matched.
   - `evaluation.gate()` had no stressed-precision or stressed-recall regression limits, allowing a candidate with +0.02 stressed F1 (from recall) to pass even if stressed precision dropped from 0.83 to 0.74.

---

## 4. Changes Implemented

- **Hardware-aware execution**:
  - Added [`src/closed_loop/hardware.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/hardware.py): `detect_hardware()`, `resolve_device()` (supports `auto`, `cpu`, `mps`, `cuda`; raises `ValueError` on unavailable explicit devices rather than silently falling back), `peak_memory_mb()`, `clear_device_cache()`, `is_oom_error()`, and 16 GB unified-memory `safe_batch_cap=8`.
  - Updated [`src/closed_loop/training.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/training.py): added `device`, `allow_oom_recovery`, `min_batch`, `telemetry_out`, optimizer step counting, runtime & peak memory recording to `train_telemetry.json`, and controlled OOM recovery (halves batch and `nbs` while preserving SGD, `lr0`, `lrf=0.1`, `momentum=0.9`, `warmup_epochs=1`, `freeze`).
  - Propagated `device` through [`src/closed_loop/perception.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/perception.py), [`src/closed_loop/evaluation.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/evaluation.py), [`src/closed_loop/runner.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/runner.py), [`src/closed_loop/graph.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/graph.py), [`src/closed_loop/server.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/server.py), and [`src/closed_loop/__main__.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/__main__.py) (`--device` CLI flag and `/api/overview` hardware metadata).
- **Evaluation integrity & leakage prevention**:
  - Updated [`src/closed_loop/domains.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/domains.py): fixed `relpath()`/`abspath()` symlink handling (`os.path.abspath`), added `source_group()`, `partitions()` (group-aware disjoint `train`, `calibration`, `promotion_val`, `final_test`, `probe`), and `audit_partition_leakage()`.
  - Updated [`src/closed_loop/evaluation.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/evaluation.py): `build_heldout()` now writes versioned `heldout_manifest.json` (`MANIFEST_VERSION = "1.0"`) with `source_image`, `source_sha256`, `source_group`, `condition`, `severity`, `seed`, and `sha256`, using `benchmark_id` for identical corruptions across comparable runs; added `verify_identical_eval_data()`.
  - Updated `training.write_dataset()` so `data.yaml` sets `val: images/val` (never `images/train`), populated from a small disjoint `calibration` slice in `graph.prepare_dataset()`.
- **Precision investigation infrastructure**:
  - Updated [`src/closed_loop/perception.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/perception.py): added `classify_false_positives()` (`background_hallucination`, `duplicate_detection`, `class_confusion`, `localization_error`), `aggregate_fp_diagnostics()` (by type, condition, severity band, predicted class, confidence band), and `threshold_sweep()` (confidence + NMS IoU sweeps, PR curve, calibrated vs fixed operating point, forbidding `partition="final_test"`).
  - Updated `graph.py` (`evaluate_generated`, `verify_failures`, `prepare_dataset`) to capture verified false-positive hard cases (`fp_count > 0`) and include representative negative/background replay samples when available.
- **Expanded regression gate**:
  - Updated `evaluation.gate()` in [`src/closed_loop/evaluation.py`](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/evaluation.py): preserved all 4 legacy checks, added configurable `max_stressed_precision_drop=0.05` and `max_stressed_recall_drop=0.02`, added `condition_regressions`, distinguished `legacy_status` vs `expanded_status`, and added `INVALID` guards for empty datasets, undefined metrics, object-count mismatches, and `before`/`after` item mismatches.
- **DeepPCB readiness**:
  - Added [`configs/domain1_deeppcb.yaml`](file:///Users/shash/Downloads/5th_el/Perceptron/configs/domain1_deeppcb.yaml) matching DeepPCB's 6-class order and pointed `pcb` in `domains.py` to `experiments/domain1_pcb/best_trained_pcb.pt` while preserving `experiments/domain1_pcb/best.pt` and `configs/domain1_pcb.yaml` untouched.
  - Added [`configs/deeppcb_baseline.yaml`](file:///Users/shash/Downloads/5th_el/Perceptron/configs/deeppcb_baseline.yaml) and [`notebooks/05_colab_deeppcb_baseline.ipynb`](file:///Users/shash/Downloads/5th_el/Perceptron/notebooks/05_colab_deeppcb_baseline.ipynb) for reproducible Colab GPU baseline training.

---

## 5. Dataset and Checkpoint Audit

### Checkpoints

| Artifact | Arch / Size | SHA-256 (prefix) | Classes (`nc`) | Provenance |
|---|---|---|---|---|
| `best.pt` (`iddaw_yolov8m_baseline/weights/best.pt` symlink) | YOLOv8m / 49.62 MB | `fd85cedb35d8...` | 7 (`car`, `motorcycle`, `rider`, `person`, `bus`, `truck`, `auto_rickshaw`) | Trained on `configs/domain2_idd.yaml` (15 ep, AdamW, `device='0'`) |
| `yolov8m.pt` | YOLOv8m / 49.72 MB | `5d4a90cdc7a2...` | 80 (COCO) | Generic COCO pretrained weights |
| `experiments/domain1_pcb/best.pt` | YOLOv8s / 21.48 MB | `0db64d5214e8...` | 6 (`Open`, `Short`, `Mousebite`, `Spur`, `Missing-hole`, `Copper`) | External IEEE PCB dataset (`/Users/varshini24/...`); **0.0000 recall** on DeepPCB |
| `experiments/domain1_pcb/last.pt` | YOLOv8s / 21.48 MB | `81bffbcfa9c7...` | 6 (same as `best.pt`) | Same external IEEE PCB run |
| `experiments/domain1_pcb/best_trained_pcb.pt` | YOLOv8m / 197.8 MB | `7d4eb168084a...` | 6 (`open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`) | Genuine DeepPCB (`configs/domain1_pcb.yaml`, Nov 9 `baseline.json`) |

### Datasets & Partition Leakage Audit

- **IDD-AW (`data/processed/idd_aw`)**: `train=3430` (172 empty-label background images), `val=475` (19 empty-label), `missing_lbl=0`, `invalid_lines=0`, `out_of_range=0`, `train/val` overlap = `0`.
  - Group-aware `val` partitions: `calibration=147`, `promotion_val=123`, `final_test=99`, `probe=106`. `audit_partition_leakage("idd")["clean"] == True` (0 path, symlink, and sequence-group overlaps).
- **DeepPCB (`data/processed/pcb`)**: `train=1200`, `val=300`, `missing_lbl=0`, `invalid_lines=0`, `out_of_range=0`, `train/val` overlap = `0`.
  - Group-aware `val` partitions: `calibration=45`, `promotion_val=75`, `final_test=45`, `probe=135`. `audit_partition_leakage("pcb")["clean"] == True` (0 path, symlink, and group overlaps).

---

## 6. Hardware Benchmark Results

- **Training smoke test** (`best_trained_pcb.pt`, 8 DeepPCB train images, 1 epoch, `imgsz=640`, `SGD lr0=0.002`, `freeze=10`, `device=cpu`):
  - `batch=4`: runtime `37.41s` (includes first-run Matplotlib font-cache build), peak RSS `1104.8 MiB`, `optimizer_steps=2`.
  - `batch=8`: runtime `15.07s`, peak RSS `1968.5 MiB` (~1.97 GB of 16 GB unified memory), `optimizer_steps=1`.
  - Selected default `batch=8` (`safe_batch_cap=8` on 16 GB unified memory).
- **IDD-AW calibration sweep smoke test** (`idd-base`, 6 calibration images × clean + fog `0.65`, `device=cpu`):
  - Fixed `(conf=0.25, nms_iou=0.45)`: `tp=70, fp=17, fn=86, precision=0.8046, recall=0.4487, f1=0.5761` (`background_hallucination=5, class_confusion=4, duplicate_detection=3, localization_error=5`).
  - Best F1 in sweep `(conf=0.15, nms_iou=0.45)`: `tp=74, fp=22, fn=82, precision=0.7708, recall=0.4744, f1=0.5873` (`background_hallucination=10`).

---

## 7. DeepPCB Readiness Status

- **Status**: **Ready for closed-loop experiments** using recovered `experiments/domain1_pcb/best_trained_pcb.pt` + [`configs/domain1_deeppcb.yaml`](file:///Users/shash/Downloads/5th_el/Perceptron/configs/domain1_deeppcb.yaml).
- **Clean-image evaluation on DeepPCB `promotion_val` (75 images, 505 GT objects)** at `conf=0.25, iou=0.45`:
  - `tp=465, fp=137, fn=40` → **precision `0.7724`**, **recall `0.9208`**, **F1 `0.8401`**.
  - Per-class recall: `copper=0.9494`, `mousebite=0.9406`, `open=0.8333`, `pin-hole=0.9655`, `short=0.9143`, `spur=0.9167`.
  - FP breakdown: `background_hallucination=91`, `duplicate_detection=23`, `class_confusion=16`, `localization_error=7`.
- **Colab GPU workflow**: [`configs/deeppcb_baseline.yaml`](file:///Users/shash/Downloads/5th_el/Perceptron/configs/deeppcb_baseline.yaml) + [`notebooks/05_colab_deeppcb_baseline.ipynb`](file:///Users/shash/Downloads/5th_el/Perceptron/notebooks/05_colab_deeppcb_baseline.ipynb) prepared for full 50-epoch training on Colab GPU.

---

## 8. Test Results

- `tests/closed_loop/test_closed_loop.py`: **7/7 passed** (including `test_full_loop_pcb_approval_retrain_gate` end-to-end LangGraph run with real YOLO inference and 1-epoch fine-tune).
- `tests/closed_loop/test_remediation_phase1.py`: **10/10 passed** in `2.27s` (hardware detection/override, `create_run` device propagation, `write_dataset` non-aliasing, SGD/`nbs`/freeze + OOM recovery, checkpoint class compatibility, zero partition leakage, benchmark manifest determinism, FP classification & calibration sweep guard, expanded regression gate & `INVALID` edge cases).
- **Server verification**: `server.route("GET", "/api/overview", {}, {})` returned `default_device="cpu"`, `hardware.safe_batch_cap=8`, `pcb` current model `pcb-base` (`experiments/domain1_pcb/best_trained_pcb.pt`), and `runner.create_run()` inherited `device="auto"` and `batch=8`.
- **Pre-existing unrelated test failures** observed in initial full-repo `pytest -q` (363 passed, 13 failed before our edits):
  - `tests/physical_state/test_dashboard.py` (10 failures): environment `pyarrow` requires NumPy 2.0+, found `1.26.4`.
  - `tests/test_dashboard_campaign_service.py` (2 failures): sandbox blocks local socket/URL `urlopen` (`Operation not permitted`).

---

## 9. Remaining Blockers

1. **Rosetta x86_64 Python environment**: `.venv/bin/python` runs under `x86_64` emulation on Apple M5, disabling `mps` acceleration (`torch.backends.mps.is_available() == False`). Rebuilding `.venv` with native `arm64` Python will unlock MPS acceleration.
2. **Legacy `physical_state` Streamlit environment**: `pyarrow` / NumPy 1.26.4 mismatch in `.venv` blocks `tests/physical_state/test_dashboard.py`.
3. **Full-scale 50-epoch DeepPCB baseline training**: Impractical on local CPU; deferred to Colab GPU via `notebooks/05_colab_deeppcb_baseline.ipynb`.

---

## 10. Exact Proposed Experiment Configurations for Next Phase

1. **IDD-AW Closed-Loop Precision-Preserving Run**:
   - `domain="idd"`, `parent_model="idd-base"` (`iddaw_yolov8m_baseline/weights/best.pt`), `benchmark_id="idd-v1"`, `device="auto"`, `batch=8`, `epochs=10`, `freeze=10`, `lr0=0.002`, `replay_ratio=1.0`, `heldout_size=48`, `max_conditions=2`, `related_images=24`, `variant_seeds=2`.
   - Run `perception.threshold_sweep(..., partition="calibration")` on `idd-base` and the candidate to separate operating-point effects from weight-update effects before evaluating `final_test`.
2. **DeepPCB Closed-Loop Run**:
   - `domain="pcb"`, `parent_model="pcb-base"` (`experiments/domain1_pcb/best_trained_pcb.pt`), `benchmark_id="pcb-v1"`, `device="auto"`, `batch=8`, `epochs=10`, `freeze=10`, `lr0=0.002`, `replay_ratio=1.0`, `heldout_size=60`, `max_conditions=2`, `related_images=24`, `variant_seeds=2`.
   - Regression gate policy: `min_stressed_f1_gain=0.01`, `max_clean_recall_drop=0.02`, `max_clean_precision_drop=0.03`, `max_stressed_precision_drop=0.05`, `max_stressed_recall_drop=0.02`.
