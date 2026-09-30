# Closed-Loop Agentic Perception Stress-Testing

Across Two Domains: Industrial PCB Defects & Autonomous Driving under Adverse Weather

---

## 1. Project Overview & Core Concept

**Closed-Loop Agentic Perception Stress-Testing** is an LLM-orchestrated autonomous testing framework designed to expose and remediate vulnerabilities in visual perception models (YOLO). Rather than relying on passive test suites, an agentic loop actively explores failure modes, generates targeted adversarial and edge-case scenarios, verifies true detector failures via a Vision-Language Model (VLM) judge, logs hard cases into structured storage, and triggers policy-governed retraining cycles to iteratively harden the perception system.

### Dual-Domain Evaluation
* **Domain 1: Industrial PCB Surface Defect Detection (`DeepPCB`)**
  * High-precision defect identification (e.g., `open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`) on printed circuit boards under varied lighting, scaling, and manufacturing variations.
* **Domain 2: Unstructured Autonomous Driving under Adverse Weather (`IDD-AW`)**
  * Object detection (`car`, `motorcycle`, `rider`, `person`, `bus`, `truck`, `auto_rickshaw`) in complex Indian driving environments characterized by adverse weather (dense fog, heavy rain, low-light/night conditions, reflections, glare, and dust).

---

## 2. Architectural Layers & Technology Mapping

| Layer | Technology / Framework | Role & Responsibility |
|---|---|---|
| **Orchestration & Decision** | **LangChain** + **LangGraph** | Stateful agent graph managing cyclic transitions, failure mode exploration, historical memory, and execution checkpointing. |
| **Scenario Generation** | **NVIDIA Cosmos** NIMs (build.nvidia.com) & Diffusion/Procedural Fallbacks | Synthesizes photorealistic adverse conditions, domain corruptions, and edge-case imagery based on targeted prompts. |
| **Perception Layer** | **Ultralytics YOLO (v8 / v11)** | Standard object detection models generating bounding boxes, class predictions, and confidence scores across benchmark domains. |
| **Verification & Failure Analysis** | **IoU Rules Engine** + **VLM Judge** (GPT-4o / Nemotron-Vision) | Dual-mode validation: rule-based IoU/confidence thresholds cross-referenced with VLM verification to filter hallucinations and isolate true false positives/negatives. |
| **Hard-Case Store** | Structured Local Storage / Metadata DB | Catalogs hard test samples with metadata: source image, generator prompt, failure taxonomy, predicted vs. ground-truth bounding boxes, confidence scores, and checkpoint ID. |
| **Retraining Pipeline** | Automated Ultralytics Training Loop | Triggers fine-tuning policies when hard-case quotas are met, followed by standardized mAP@50 and mAP@50:95 benchmark evaluations against fixed validation splits. |

---

## 3. Agentic Workflow Loop

```text
[Agent / LangGraph State] 
      │ (selects under-tested failure mode from history)
      ▼
[Scenario Generator (NVIDIA Cosmos / Fallback)]
      │ (synthesizes degraded / edge-case image)
      ▼
[Perception Model (YOLO Detector)]
      │ (outputs bounding boxes & confidence scores)
      ▼
[Failure Analysis / VLM Judge]
      │ (verifies true false-positives / false-negatives)
      ▼
[Hard-Case Store & Metric Evaluator]
      │ (logs failure metadata)
      ▼
[Controlled Retraining Trigger] ──> [New Model Checkpoint & Evaluation] ──> (Loop Repeats)
```

---

## 4. Agent Tooling Interface

The LangGraph closed-loop orchestrator interacts with system components through standard `@tool` interfaces defined in `src/agent/tools.py`:

* `generate_scenario(prompt: str, domain: str) -> str`: Calls NVIDIA Cosmos NIM API (or procedural fallbacks) to generate synthetic edge-case imagery corresponding to the requested prompt.
* `run_perception(image_path: str, domain: str) -> dict`: Executes inference with the active YOLO checkpoint on the specified image and returns bounding boxes, labels, and confidences.
* `analyze_failure(image_path: str, detections: list, ground_truth: list) -> dict`: Evaluates predictions using IoU thresholds and prompts the VLM Judge to confirm authentic detection errors vs. annotation artifacts.
* `save_hard_case(image_path: str, failure_meta: dict) -> bool`: Commits verified hard samples and failure metadata (prompt, IoU, classes, confidence, checkpoint) to the hard-case repository.
* `get_test_history(domain: str) -> list`: Retrieves previously executed stress-test scenarios and failure statistics to guide exploration of under-tested failure domains.
* `evaluate_model(checkpoint_path: str, domain: str) -> dict`: Benchmarks a given model checkpoint on canonical test sets, producing mAP, precision, and recall metrics.
* `start_training(domain: str, hard_cases_dir: str) -> str`: Triggers supervised fine-tuning incorporating collected hard cases and outputs a new model checkpoint path.

---

## 5. Dataset Setup, License & Academic Citation

### Indian Driving Dataset (IDD-AW) License Constraints
This project utilizes the IDD-AW dataset. The dataset is strictly for non-commercial research use only and cannot be redistributed.

* No raw or modified images/datasets can be committed, distributed, or tracked in git (derivative works are restricted to abstract representations such as trained weights, metrics, and configs).
* All raw images and processed datasets must stay strictly local in `data/` and be ignored.
* Any presentation/visualization tooling must respect the privacy clause (prohibiting face identification, vehicle identification, or displaying raw faces/license plates).

### Dataset Setup Guide
1. Register and obtain an access token from the INSAAN portal: [insaan.iiit.ac.in](https://insaan.iiit.ac.in).
2. Download the dataset into `data/raw/` using `scripts/download_idd_aw.sh`.

### Citation
Please cite the IDD paper and portal (insaan.iiit.ac.in) if you use this repository in academic works.
