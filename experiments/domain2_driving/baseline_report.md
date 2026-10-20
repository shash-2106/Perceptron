# Domain 2 Baseline Perception Report: Autonomous Driving under Adverse Weather (IDD-AW)

**Milestone**: Phase 2 Baseline Perception Model (Driving Domain)  
**Architecture**: Ultralytics YOLOv8m (25.8M parameters, 78.7 GFLOPs)  
**Trained on**: Google Colab NVIDIA Tesla T4 GPU (15 epochs, imgsz=640, batch=16, AdamW optimizer)  
**Dataset Split**: IDD-AW (3,430 train images / 475 validation images, 4,149 instances)  
**Adverse Weather Conditions**: Dense Fog, Monsoon Rain, Low-light / Night, Snow  
**Evaluation Script**: Shared Perception Evaluator (`scripts/run_eval.py`)

---

## 1. Summary Performance Metrics

| Metric | Score | Description |
|---|:---:|---|
| **mAP@50** | **65.43%** | Mean Average Precision at IoU threshold 0.50 |
| **mAP@50-95** | **47.25%** | Primary COCO benchmark metric (IoU 0.50 to 0.95) |
| **Precision** | **76.59%** | True positive accuracy of bounding box detections |
| **Recall** | **58.41%** | Coverage of ground-truth objects detected under adverse weather |

---

## 2. Per-Class Performance Breakdown

| Class ID | Target Category | Precision | Recall | mAP@50 | mAP@50-95 | Notes / Failure Susceptibility |
|:---:|---|:---:|:---:|:---:|:---:|---|
| `0` | **car** | 0.8267 | 0.8439 | **0.8861** | 0.6992 | Strongest baseline category; high recall even in rain/fog |
| `1` | **motorcycle** | 0.7980 | 0.4499 | **0.5400** | 0.2664 | Low recall under low-light and spray conditions |
| `2` | **rider** | 0.8006 | 0.3973 | **0.4831** | 0.2689 | Severe occlusion and scale ambiguity |
| `3` | **person** | 0.7342 | 0.3755 | **0.4495** | 0.2471 | Vulnerable to fog attenuation and dark silhouettes (Primary failure target for Phase 3) |
| `4` | **bus** | 0.6615 | 0.7101 | **0.7514** | 0.6578 | High bounding box stability due to large physical size |
| `5` | **truck** | 0.6880 | 0.6050 | **0.6834** | 0.5300 | Medium-high performance; affected by night glare |
| `6` | **auto_rickshaw** | 0.8526 | 0.7069 | **0.7870** | 0.6378 | Characteristic shape recognized well; rain reflections lower recall |

---

## 3. Analysis & Key Insights for Phase 3 (Cosmos Scenario Generation)

1. **Vulnerability Isolation**:
   * Vulnerable Road Users (VRUs) — specifically `person` (Recall: 37.5%, mAP50: 44.9%), `rider` (Recall: 39.7%, mAP50: 48.3%), and `motorcycle` (Recall: 45.0%, mAP50: 54.0%) — demonstrate significant performance degradation under adverse weather conditions compared to larger structured vehicles (`car`: 88.6%, `auto_rickshaw`: 78.7%).
2. **Generative Stress-Testing Targets**:
   * In Phase 3, NVIDIA Cosmos prompts should target dense fog particulate scattering, heavy windshield rain distortion, and low-light headlight glare scenarios specifically focusing on pedestrians and two-wheelers to systematically trigger edge-case failures.
