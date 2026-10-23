# Closed-Loop Agentic Perception Stress-Testing

**Dual Domains**: Industrial PCB Defects (`DeepPCB`) & Autonomous Driving under Adverse Weather (`IDD-AW`)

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
| **Phase 3** | NVIDIA Cosmos NIM API Integration & Fallbacks | **In Progress** | Cosmos API client, procedural corruption fallbacks (fog, rain, low-light), prompt engineering based on baseline weak spots. |
| **Phase 4** | Closed-Loop Agentic Workflow | **Planned** | LangGraph cyclic state machine, tool definitions, automated failure triage. |
| **Phase 5** | Hard-Case Curation & Retraining Loop | **Planned** | Structured hard-case storage, iterative fine-tuning trigger, regression testing. |
| **Phase 6** | Shared UI & Demonstration | **Planned** | Interactive Streamlit/React dashboard visualizing before/after stress-testing. |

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

To continue training the PCB detector from the existing checkpoint, use the dedicated continuation script:

```bash
python scripts/continue_yolov8s_20ep.py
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
│   │   └── metrics.py             # Metric computation & unified JSON serialization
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

## 7. Dataset License & Academic Compliance

### Indian Driving Dataset (IDD-AW)
This repository uses the IDD-AW dataset under strict academic non-commercial research terms:
* **No Image Redistribution**: Raw or modified dataset images must never be committed to git or hosted publicly. All datasets reside strictly in local `data/` (ignored by `.gitignore`).
* **Privacy Protections**: Visualizations must strictly avoid public identification of faces, vehicle license plates, or individual identities.
* **Citation**: If referencing IDD-AW in publications, cite the original IDD and IDD-AW publications via [insaan.iiit.ac.in](https://insaan.iiit.ac.in).

---

## 8. Git Commit Guidelines

When committing to this repository:
1. **Never commit binary weights**: `*.pt`, `*.onnx`, and `*.engine` are excluded via `.gitignore`. Store checkpoints locally in `runs/`.
2. **Never commit raw data**: Ensure `data/` and all archives (`*.zip`, `*.tar.gz`) remain untracked.
3. **Commit evaluation metrics**: Always record benchmark runs using `scripts/run_eval.py` into `experiments/{domain}/baseline_eval.json`.
4. **Secrets protection**: Never commit `.env` or credentials. Use `.env.example` as a template.
