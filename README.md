# Closed-Loop Agentic Perception Stress-Testing

> **Physical-state research system (PDF specification).** The closed-loop agent for
> *perception of physical state under changing observation conditions* (three simulated
> environments, temporal estimator with uncertainty, LangGraph loop with human approval,
> retraining and regression gate, experiment protocol, Streamlit dashboard) lives in
> `src/physical_state/`. See [docs/physical_state/README.md](docs/physical_state/README.md) for
> installation, the dashboard and a step-by-step demo script, and
> [docs/physical_state/PHASE0_AUDIT.md](docs/physical_state/PHASE0_AUDIT.md) for the source
> reconciliation and architecture. The YOLO detection track below is unchanged.
>
> ```powershell
> .\.venv\Scripts\python.exe -m streamlit run src/physical_state/dashboard/app.py
> ```

**Dual Domains**: Industrial PCB Defects (`DeepPCB`) & Autonomous Driving under Adverse Weather (`IDD-AW`)

> **Closed-Loop Web Application & Continual Learning Release (`rc-phase4-final` / `rc-prod-parity`)**
> Launch the local Perceptron web application with native Apple Silicon MPS acceleration:
> ```bash
> .venv_arm64/bin/python -m src.closed_loop serve --host 127.0.0.1 --port 8600 --device mps
> ```
> Run the closed-loop test suite (`20 passed` on ARM64 MPS):
> ```bash
> .venv_arm64/bin/python -m pytest tests/closed_loop/ -q
> ```
> See [FINAL_RELEASE_REPORT.md](docs/FINAL_RELEASE_REPORT.md), [DEMO_RUNBOOK.md](docs/DEMO_RUNBOOK.md), [RESEARCH_APPLICATION_PARITY_AUDIT.md](docs/RESEARCH_APPLICATION_PARITY_AUDIT.md), [TRAINING_DATA_READINESS_POLICY.md](docs/TRAINING_DATA_READINESS_POLICY.md), and [MULTI_GENERATION_LEARNING.md](docs/MULTI_GENERATION_LEARNING.md).

---

## 1. Project Overview & Core Concept

**Closed-Loop Agentic Perception Stress-Testing** is an LLM-orchestrated autonomous testing framework designed to systematically expose, isolate, and remediate vulnerabilities in visual perception models (YOLO). Rather than relying on passive test suites, an agentic loop actively explores failure modes, generates targeted adversarial edge cases via generative models (NVIDIA Cosmos NIM API & procedural fallbacks), verifies true detector failures using a Vision-Language Model (VLM) judge, catalogs failure modes into a hard-case store, and triggers policy-governed retraining cycles to iteratively harden the perception model.

```
       ┌──────────────────────────────────────────────────────────┐
       │                LangGraph Orchestrator Loop               │
       └────────────────────────────┬─────────────────────────────┘
                                    │ Generates targeted prompt
                                    ▼
       ┌──────────────────────────────────────────────────────────┐
       │   Scenario Generator (NVIDIA Cosmos NIM / Fallbacks)     │
       │   - Dense fog, heavy rain, night glare, motion blur      │
       └────────────────────────────┬─────────────────────────────┘
                                    │ Synthetic / edge-case image
                                    ▼
       ┌──────────────────────────────────────────────────────────┐
       │             Perception Layer (YOLOv8m)                   │
       │   - Bounding boxes, class predictions, confidences       │
       └────────────────────────────┬─────────────────────────────┘
                                    │ Predictions vs Ground Truth
                                    ▼
       ┌──────────────────────────────────────────────────────────┐
       │           VLM Judge & Failure Verification               │
       │   - Filters false positives & flags authentic misses     │
       └────────────────────────────┬─────────────────────────────┘
                                    │ Verified hard failure
                                    ▼
       ┌──────────────────────────────────────────────────────────┐
       │           Hard-Case Store & Metric Evaluator             │
       │   - Logs failure taxonomy, IoU, class, and metadata      │
       └────────────────────────────┬─────────────────────────────┘
                                    │ Retraining threshold reached
                                    ▼
       ┌──────────────────────────────────────────────────────────┐
       │         Controlled Retraining & Benchmark Eval           │
       │   - Re-evaluates against fixed validation splits         │
       └──────────────────────────────────────────────────────────┘
```

---

## 2. Project Status & Roadmap

| Phase | Milestone | Status | Key Deliverables |
|---|---|---|---|
| **Phase 1** | Project Setup & Architecture | **Completed** | Unified directory layout, configs, requirements, git structure. |
| **Phase 2** | Baseline Model Training & Shared Evaluation | **Completed** | Standardized preprocessors, YOLOv8m baselines trained on both domains, unified JSON metric logging, evaluation script. |
| **Phase 3** | Zero-Cost Scenario Generation & Stress Benchmarks | **Completed** | 100% free procedural corruption engine (fog, rain, glare, low-light, blur, occlusion), multi-severity stress benchmarks. |
| **Phase 4** | Closed-Loop Agentic Workflow | **Completed** | LangGraph cyclic state machine (`observe -> decide -> execute`), Groq LLaMA 3.3 controller, tool definitions. |
| **Phase 5** | Hard-Case Curation & Retraining Pipeline | **Completed** | SQLite `HardCaseStore`, deterministic duplicate-aware splitter, YOLO dataset exporter, integrity & leakage validator. |
| **Phase 6** | Shared UI & Interactive Dashboard | **Completed** | Dynamic Streamlit dashboard supporting dual objectives (Failure Evaluation vs. Hardening/Retraining). |

---

## 3. Baseline Benchmark Results (Phase 2)

Both baseline models were trained using **Ultralytics YOLOv8m** for **15 epochs** at image resolution **$640 \times 640$** on fixed validation splits.

### Overall Domain Summary

| Domain | Dataset | Task | Train / Val Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 | Baseline Artifact |
|---|---|---|---|---|---|---|---|---|---|
| **Domain 1** | DeepPCB | Industrial Defect Detection | 1,000 / 500 | 4,772 | **88.34%** | **83.10%** | **86.49%** | **25.85%** | [`experiments/domain1_pcb/baseline_eval.json`](experiments/domain1_pcb/baseline_eval.json) |
| **Domain 2** | IDD-AW | Adverse Weather Driving | 3,430 / 475 | 4,149 (val) | **76.59%** | **58.41%** | **65.43%** | **47.25%** | [`experiments/domain2_driving/baseline_eval.json`](experiments/domain2_driving/baseline_eval.json) |

### PCB Continued-Training Results

Following the Phase 2 DeepPCB baseline, the PCB detector was further trained for **20 additional epochs** starting from the existing YOLOv8s checkpoint. The final evaluation was performed on **760 validation images** using the resulting `best.pt` checkpoint.

| Model | Validation Images | Detection Accuracy* | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|---:|
| **PCB YOLOv8s — Continued 20 Epochs** | **760** | **75.73%** | **89.70%** | **82.60%** | **87.20%** | **38.30%** |

\*Detection accuracy is calculated as **TP / (TP + FP + FN)** at **IoU ≥ 0.5** using a confidence threshold of **0.347**. This is a detection-specific accuracy measure and should not be interpreted as conventional classification accuracy.

The continued model improved the primary detection metrics compared with the original PCB baseline, with **mAP@50 increasing from 86.49% to 87.20%** and **mAP@50-95 increasing from 25.85% to 38.30%**.

### Per-Class Performance Breakdown

#### Domain 1: DeepPCB (Industrial Defect Detection)

**Continued-training model:**

| Class | Accuracy | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| `open` | **81.98%** | **90.70%** | **87.70%** | **91.00%** | **38.50%** |
| `short` | **72.23%** | **88.50%** | **79.70%** | **84.50%** | **33.90%** |
| `mousebite` | **78.32%** | **93.80%** | **83.40%** | **90.90%** | **38.30%** |
| `spur` | **78.27%** | **90.40%** | **86.50%** | **89.60%** | **44.00%** |
| `missing-hole` | **70.41%** | **88.40%** | **76.60%** | **81.80%** | **37.30%** |
| `copper` | **73.45%** | **86.60%** | **81.80%** | **85.50%** | **37.50%** |

*Best-performing classes by mAP@50 are `open` (91.00%) and `mousebite` (90.90%). The most challenging classes by recall are `missing-hole` (76.60%) and `short` (79.70%).*

#### Domain 2: IDD-AW (Autonomous Driving under Adverse Weather)
* **High Performers**: `car` (88.61% mAP50), `auto_rickshaw` (78.70% mAP50), `bus` (75.14% mAP50), `truck` (68.34% mAP50)
* **Vulnerable Road Users (Stress-Testing Target)**:
  * `person`: **37.55% Recall** (44.95% mAP50)
  * `rider`: **39.73% Recall** (48.31% mAP50)
  * `motorcycle`: **44.99% Recall** (54.00% mAP50)

> [!IMPORTANT]
> **Key Finding for Phase 3**: Under adverse conditions (dense fog, night glare, water reflections), vulnerable road users (`person`, `rider`, `motorcycle`) suffer severe recall drops (<45%). The generative agent in Phase 3 will specifically synthesize adversarial prompts targeting pedestrians in rain spray and riders obscured by fog.

---

## 4. Team Member Quickstart Guide

### 4.1. Environment Setup

Clone the repository and install dependencies:
```bash
git clone <repo-url>
cd Perceptron

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Open .env and add:
# NVIDIA_API_KEY=your_key_here
```

### 4.2. Dataset Preparation

#### Domain 1: DeepPCB
```bash
python src/perception/convert_pcb.py
```
The converter expects the original dataset under
`data/raw/pcb/DeepPCB/{train,valid,test}/images` and matching `labels`
directories. It converts available labeled samples into
`data/processed/pcb/images/{train,val}` and `labels/{train,val}`; it does not
download the dataset. Confirm the raw input exists before running it: creating
an output directory is not evidence that images or annotations were converted.

#### Domain 2: IDD-AW (Indian Driving Dataset - Adverse Weather)
1. Download `iddaw.tar.gz` from the official [INSAAN portal](https://insaan.iiit.ac.in).
2. Unpack into `data/raw/IDDAW/`:
   ```bash
   mkdir -p data/raw/IDDAW
   tar -xzf iddaw.tar.gz -C data/raw/IDDAW/
   ```
3. Run the conversion script to parse polygon JSON annotations into normalized YOLO format:
   ```bash
   python src/perception/convert_idd_aw.py \
       --raw-dir data/raw/IDDAW \
       --output-dir data/processed/idd_aw
   ```
   *Output*: 3,430 training images, 475 validation images, 34,373 bounding boxes across 7 classes (`car`, `motorcycle`, `rider`, `person`, `bus`, `truck`, `auto_rickshaw`) covering 4 weather conditions (`FOG`, `LOWLIGHT`, `RAIN`, `SNOW`).

4. *(Optional)* Create an ultra-compact package for cloud/Colab training:
   ```bash
   python scripts/export_yolo_package.py \
       --input-dir data/processed/idd_aw \
       --output-zip iddaw_yolo.zip
   ```
   *Compression*: Downsamples $2048 \times 1536$ PNGs to native $640 \times 640$ JPEG (quality 85). Compresses the 19 GB dataset down to ~185 MB with **0% degradation** in bounding box coordinate accuracy.

### 4.3. Baseline Model Training

#### Local Training
```bash
# Domain 1: Industrial PCB
python run_baseline.py --domain pcb --epochs 15 --batch 16

# Domain 2: Driving
python run_baseline.py --domain driving --epochs 15 --batch 16
```

#### Google Colab GPU Training (Recommended for Domain 2)
Training YOLOv8m on laptops without dedicated NVIDIA GPUs can lead to thermal throttling. Use [`notebooks/02_domain2_baseline.ipynb`](notebooks/02_domain2_baseline.ipynb) on Google Colab (Tesla T4 GPU):
- Total training time: ~25 minutes (0.419 hours).
- Checkpoints saved to `runs/detect/experiments/driving/baseline_run/weights/best.pt`.

### PCB Continued Training

To continue training the PCB detector from the existing checkpoint, use the continuation script:

```bash
python src/perception/yolov8_20epoch_continuation.py
```

The resulting best checkpoint is:

```text
runs/yolov8s_standard/continued_20ep/train/weights/best.pt
```

The corresponding accuracy evaluation is stored in:

```text
runs/yolov8s_standard/continued_20ep/accuracy/accuracy_report.json
```

#### Live Training Monitor
Track training progress in real-time in a separate terminal:
```bash
python scripts/sync_metrics.py --domain driving --interval 15
```

### 4.4. Shared Model Evaluation

Run standardized evaluation on any trained checkpoint to output benchmark JSON metrics:
```bash
python scripts/run_eval.py \
    --weights runs/detect/experiments/driving/baseline_run/weights/best.pt \
    --data configs/domain2_idd.yaml \
    --output experiments/domain2_driving/baseline_eval.json \
    --split val
```

### PCB shared-campaign readiness

The PCB campaign uses the shared LangGraph workflow and `PCBAdapter`; the adapter
does not fall back to the driving checkpoint or silently substitute another
dataset split. The default configuration is
[`configs/domain1_pcb.yaml`](configs/domain1_pcb.yaml), which currently names
`data/processed/pcb` as its dataset root and `images/train` and `images/val` as
its splits.

In the repository/workspace inspected for this validation, the configured
processed dataset is absent. The converter's expected raw source,
`data/raw/pcb/DeepPCB`, and the PCB training script's source,
`src/perception/dataset`, are also absent. The available PCB split counts in that
workspace were:

| Split | Images | Matching YOLO label files |
|---|---:|---:|
| train | 0 | 0 |
| val | 0 | 0 |
| test | 0 | 0 (no test split is configured or present) |

These are local workspace findings, not claims about other machines or the
historical benchmark artifacts in this README. No configuration path was changed
to a guessed location, no placeholder directories or annotations were created,
and no real PCB smoke campaign was run. A real campaign must wait until the
actual dataset is available and its existing split layout is confirmed. If only
a genuine test split is available, pass `--dataset-split test` explicitly for
diagnostic inference; do not describe it as validation or training evaluation.
When labels are missing, the adapter records ground truth as unavailable and
does not infer failures or evaluation metrics from predictions alone.

Both `experiments/domain1_pcb/best.pt` and `experiments/domain1_pcb/last.pt`
were successfully loaded with Ultralytics as detection checkpoints. Each exposes
the six PCB classes configured in the dataset YAML, in order: `Open`, `Short`,
`Mousebite`, `Spur`, `Missing-hole`, and `Copper`. `PCBAdapter` defaults to
`experiments/domain1_pcb/best.pt`; its supported transformations are
`lighting_variations`, `reflections`, `blur`, and `occlusion`. The adapter
validates checkpoint class names against dataset classes before inference.

PCB adapter regression tests cover configured-path and split resolution,
missing-split errors without test-split substitution, best-checkpoint/class
compatibility, supported image discovery, missing-annotation handling, and
shared-graph integration. The tests use temporary fixtures for controlled unit
coverage; the real-dataset test is skipped when the configured split is absent.
The last recorded validation run was:

```powershell
python -m pytest tests/agentic_validation -v
# 32 passed, 1 skipped

python -m pytest -q
# 225 passed, 8 skipped
```

These test results do not constitute a real PCB inference run. For a smoke
campaign after installing the actual dataset at the paths declared by the YAML,
use only supported transformations and the PCB checkpoint explicitly:

```powershell
python -m scripts.run_perceptron_agent --domain pcb --config configs/domain1_pcb.yaml --dataset-split val --objective discover_failures --max-iterations 1 --images-per-iteration 2 --transforms lighting_variations blur --seed 42 --checkpoint experiments/domain1_pcb/best.pt --output-dir artifacts/agent_campaigns
```

The campaign should only be reported as a successful real smoke run after its
report confirms the PCB adapter, the selected dataset split, the PCB checkpoint,
real source images, and completed model inference.

---

## 5. Repository Structure

```text
Perceptron/
├── configs/
│   ├── domain1_pcb.yaml           # DeepPCB dataset configuration (6 classes)
│   └── domain2_idd.yaml           # IDD-AW dataset configuration (7 classes)
├── experiments/
│   ├── domain1_pcb/
│   │   └── baseline_eval.json     # Verified DeepPCB baseline metrics (mAP: 86.49%)
│   └── domain2_driving/
│       ├── baseline_eval.json     # Verified IDD-AW baseline metrics (mAP: 65.43%)
│       └── baseline_report.md     # Detailed per-class analysis & weather insights
├── notebooks/
│   ├── 01_domain1_baseline.ipynb  # DeepPCB pipeline & training workflow
│   ├── 02_domain2_baseline.ipynb  # IDD-AW pipeline, Colab GPU training & eval
│   └── 03_cosmos_api_sanity.ipynb # NVIDIA Cosmos NIM API verification & tests
├── scripts/
│   ├── download_idd_aw.sh         # Helper script for raw IDD-AW archive
│   ├── export_yolo_package.py     # 100x dataset compressor (640x640 JPEG exporter)
│   ├── run_eval.py                # Universal benchmark evaluator (JSON output)
│   └── sync_metrics.py            # Real-time epoch-by-epoch training monitor
├── src/
│   ├── agent/                     # LangGraph closed-loop orchestrator & tools
│   ├── generation/                # Cosmos NIM API & procedural visual fallbacks
│   ├── perception/
│   │   ├── convert_idd_aw.py      # Polygon JSON to normalized YOLO label converter
│   │   ├── convert_pcb.py         # DeepPCB annotation preprocessor
│   │   ├── detector.py            # YOLODetector wrapper class
│   │   ├── metrics.py             # Metric computation & unified JSON serialization
│   │   ├── train_yolov8_standard.py # PCB standard YOLO training script
│   │   └── yolov8_20epoch_continuation.py # PCB continuation training script
│   └── utils/                     # General utilities and helpers
├── .env.example                   # Template for environment variables (API keys)
├── .gitignore                     # Git ignore rules (weights, data, raw archives)
├── README.md                      # Primary project documentation & team onboarding
├── requirements.txt               # Python package dependencies
└── run_baseline.py                # CLI runner for baseline training
```

---

## 6. Shared Perception Module API

The `src/perception/` package provides reusable classes for all team members:

```python
from src.perception.detector import YOLODetector

# 1. Initialize detector
detector = YOLODetector(
    weights_path="runs/detect/experiments/driving/baseline_run/weights/best.pt",
    conf_thresh=0.25,
    iou_thresh=0.45
)

# 2. Run inference
detections = detector.predict("path/to/test_image.jpg")
# Returns list of dicts: [{"class_id": 0, "class_name": "car", "confidence": 0.89, "bbox_xyxy": [x1, y1, x2, y2]}]

# 3. Draw bounding boxes
annotated_img = detector.visualize("path/to/test_image.jpg", detections)
```

---

## 7. Scenario Generation & Perception Stress-Testing API

The `src/generation/` package provides a unified scenario generation interface supporting:
- **`UnifiedScenarioManager`**: Auto-routes to active backends with zero-downtime procedural fallback.
- **`ProceduralScenarioGenerator`**: Deterministic, physics-informed OpenCV perturbations preserving coordinate alignment:
  - *Driving*: Koschmieder fog scattering, rain streaks/droplets, night glare/halos, low light, and lens occlusion.
  - *PCB Defect Inspection*: Nonuniform illumination, specular reflections/glints, defocus/vibration blur, and particulate contamination.
- **`CosmosClient`**: Client for NVIDIA Cosmos inference API / self-hosted NIM.
- **`ManualCosmosIngestor`**: Ingests manually exported Cosmos web playground assets, extracts evaluation frames, and pairs YOLO labels with safety audit caveats.

```python
from src.generation import UnifiedScenarioManager

# Initialize manager (auto-routes or specify backend="procedural")
manager = UnifiedScenarioManager(default_backend="auto")

# Generate perturbed scenario for driving
res = manager.generate(
    image_path="data/processed/idd_aw/images/val/LOWLIGHT_149_00000008.png",
    condition="glare",
    domain="driving",
    severity=0.6
)
print("Perturbed image ready for YOLO:", res["output_image"])
```

---

## 8. Zero-Cost & Free Architecture Setup

Perceptron is designed to operate on a **100% free, zero-cost tier** for ongoing research and testing. NVIDIA Cosmos paid/cloud generative endpoints have been disabled (`COSMOS_ENABLED=false`) in favor of deterministic, coordinate-preserving procedural generation and free Groq APIs:

| Component | Provider / Engine | Tier / Pricing | Responsibility |
|---|---|---|---|
| **Scenario Generation** | `ProceduralScenarioGenerator` (OpenCV) | **100% Local / Free** | Physics-calibrated weather & defect corruptions (Fog, Rain, Night Glare, Low Light, Defocus Blur). |
| **Agent Decision Brain** | Groq (`llama-3.3-70b-versatile`) | **Free Tier** | LangGraph dynamic controller selecting next stress actions. |
| **VLM Perception Judge** | Groq (`llama-3.2-11b-vision-preview`) | **Free Tier** | Verifies true false-positives/negatives vs geometry distortion. |
| **Perception Inference** | Ultralytics YOLOv8m (`best.pt`) | **100% Local (CPU/MPS)** | Fast, localized object detection. |

### Minimal `.env` Configuration
Copy `.env.example` to `.env` and configure your free Groq key from [console.groq.com](https://console.groq.com):
```ini
# --- Agent LLM Controller (Groq Free Tier) ---
AGENT_LLM_API_KEY=gsk_your_groq_api_key_here
AGENT_LLM_BASE_URL=https://api.groq.com/openai/v1
AGENT_LLM_MODEL=llama-3.3-70b-versatile

# --- VLM Perception Judge (Groq Free Tier) ---
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_VISION_MODEL=llama-3.2-11b-vision-preview

# --- Generative Endpoints (Disabled to Prevent Costs) ---
COSMOS_ENABLED=false
```

---

## 9. Interactive Streamlit Dashboard (`src/dashboard/app.py`)

Launch the web app locally:
```bash
streamlit run src/dashboard/app.py
```

The dashboard provides dynamic, objective-driven views via the sidebar **"Testing Objective"** dropdown:

### Objective A: "Evaluate perception failures"
* **Adverse Stress Benchmark Summary**: Surfaces comprehensive quantitative degradation metrics from `outputs/stress_benchmark/driving/stress_benchmark_summary.csv`.
  * Baseline clean mAP50 vs. severe weather slices (e.g. Night Glare dropping mAP by **-28.8%**; Low Light dropping mAP by **-28.6%**).
  * Interactive delta bar charts showing loss across fog, rain, glare, low light, and occlusion.
* **Perception Lab (Adverse Injection)**:
  * Select any validation image.
  * Inject adverse conditions on-the-fly (`fog`, `rain`, `glare`, `low light`, `occlusion`) with calibrated severity (`0.1 - 1.0`).
  * Renders a 3-column live comparison: **Clean Source** vs. **Stress-Injected Image** vs. **YOLO Detections**, comparing detected objects against ground truth.

### Objective B: "Improve robustness under adverse conditions"
* **Hard-Case Storage Overview**: Tracks cataloged edge cases (**26 verified failures in IDD-AW**), storage in SQLite (`dataset/hard_cases.db`), and deterministic train/val splitting.
* **Discovered Failure Gallery**: Inspects authentic detector failures discovered during benchmark sweeps (`outputs/stress_benchmark/driving/failure_visualizations/`).
* **Dataset Export & Retraining Policy**:
  * One-click dataset export for model fine-tuning (`dataset/curated_export/`).
  * Enforces the human-in-the-loop approval gate and clean-split regression verification.

---

## 10. Hard-Case Storage, Dataset Curation & YOLO Exporter

The `src/storage/` and `src/dataset/` packages manage the second half of the closed loop:

* **`HardCaseStore`** (`src/storage/hard_case_store.py`): SQLite database storing failure scenarios, detections, bounding boxes, and judge adjudications.
* **`DatasetCurator`** (`src/dataset/curator.py`): Filters and retrieves high-value hard cases based on IoU drop and class difficulty.
* **`DatasetSplitter`** (`src/dataset/splitter.py`): Performs deterministic, duplicate-aware train/val/test splitting with zero cross-contamination.
* **`YOLOExporter`** (`src/dataset/exporter.py`): Exports curated failure sets into ready-to-train YOLO directory structures (`images/train`, `labels/train`, `data.yaml`).
* **`DatasetValidator`** (`src/dataset/validator.py`): Independently verifies bounding box coordinate integrity, label ranges, and data leakage.

---

## 11. Dataset License & Academic Compliance

### Indian Driving Dataset (IDD-AW)
This repository uses the IDD-AW dataset under strict academic non-commercial research terms:
* **No Image Redistribution**: Raw or modified dataset images must never be committed to git or hosted publicly. All datasets reside strictly in local `data/` (ignored by `.gitignore`).
* **Privacy Protections**: Visualizations must strictly avoid public identification of faces, vehicle license plates, or individual identities.
* **Citation**: If referencing IDD-AW in publications, cite the original IDD and IDD-AW publications via [insaan.iiit.ac.in](https://insaan.iiit.ac.in).

---

## 12. Git Commit Guidelines

When committing to this repository:
1. **Never commit binary weights**: `*.pt`, `*.onnx`, and `*.engine` are excluded via `.gitignore`. Store checkpoints locally in `runs/`.
2. **Never commit raw data**: Ensure `data/` and all archives (`*.zip`, `*.tar.gz`) remain untracked.
3. **Commit evaluation metrics**: Always record benchmark runs using `scripts/run_eval.py` into `experiments/{domain}/baseline_eval.json`.
4. **Secrets protection**: Never commit `.env` or credentials. Use `.env.example` as a template.

---

## 13. Adaptive Shared-Graph Campaigns

The shared LangGraph campaign can adapt driving stress conditions between
iterations using paired source/transformed detector diagnostics. The policy
records each choice, its evidence, and campaign history without creating a
second graph. A versioned dashboard snapshot and event stream are written to
each campaign's `metadata/` directory. The current Streamlit UI does not yet
consume these files.

Real CPU campaigns were completed against the IDD-AW validation split and
`iddaw_yolov8m_baseline/weights/best.pt`: a 2-iteration smoke run, a 10-iteration
robustness run, and a 4-iteration failure-discovery run. Each completed without
campaign errors. The evidence details, commands, checkpoint/data inventory,
paired diagnostic counts, and limitations are documented in
[`docs/COMMIT3_ADAPTIVE_AGENT.md`](docs/ADAPTIVE_AGENT.md); local run
reports are under `artifacts/commit3_adaptive_experiments/`.

These results are sampled paired diagnostics, not formal mAP benchmarks or
evidence of model improvement. Transformations inherit original annotations,
which require visual review before they can be considered ground truth. VLM
adjudication and hard-case persistence were skipped, regression was unavailable
without compatible benchmark reports, and no cases were human-approved for
dataset export or retraining. The optional VLM was not called. The full test
suite result is **238 passed, 8 skipped**.

---

## 14. Integrated IDD-AW Dashboard Campaigns

The existing Streamlit dashboard now has a campaign runner connected to the
shared LangGraph through a local background API. It validates IDD-AW campaign
settings, starts real campaigns, and displays actual ordered graph-stage
events, paired metrics, adaptive decisions, candidate images, persisted
history, and downloadable reports. Legacy benchmark and Perception Lab views
remain in place.

Start the API and dashboard in separate PowerShell terminals:

```powershell
$RepoRoot = (git rev-parse --show-toplevel).Trim()
Set-Location $RepoRoot
.\.venv\Scripts\python.exe -m src.dashboard.campaign_service
```

```powershell
$RepoRoot = (git rev-parse --show-toplevel).Trim()
Set-Location $RepoRoot
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Then open `http://127.0.0.1:8501`. See
[`docs/Dashboard User Guide.md`](docs/Dashboard User Guide.md) for API/event
contracts and known limits, and
[`docs/Dashboard User Guide.md`](docs/Dashboard User Guide.md) for a
step-by-step project-review demonstration. The beginner-friendly
[`docs/Dashboard User Guide.md`](docs/Dashboard User Guide.md) explains the
dashboard sections, settings, workflow, metrics, report fields, limitations,
and troubleshooting. The local API binds to loopback;
pause/cancel are unavailable because inference has no safe interrupt boundary.

The dashboard-launched IDD-AW demonstration completed a real 10-iteration
campaign (`dashboard-iddaw-20261110-1736`, 11 generated scenarios, 9 adaptive
decisions, no campaign errors) and a 2-iteration live-highlighting campaign
(`dashboard-live-loop-20261110-1800`, 3 generated scenarios, 1 decision).
During the latter run, the browser showed the actual configuration-validation
graph node as active. Reports, snapshots, ordered events, and generated images
are persisted under the corresponding `artifacts/dashboard_campaigns/`
directories; results remain diagnostic and do not claim model improvement.
The current full repository suite result and its final API
hardening is **246 passed, 8 skipped**.

For launch instructions, a walkthrough of the dashboard's headings, and
definitions of its metrics and terminology, see the root-level
[`Dashboard Guide.md`](./Dashboard%20Guide.md).
