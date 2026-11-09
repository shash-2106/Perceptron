# Qwen Image Edit Integration & Free API Proof of Concept Report

**Project:** Perceptron Perception-Failure Testing Framework  
**Target Capabilities:** Autonomous Driving (IDD-AW) & Industrial PCB Defect Inspection (DeepPCB)  
**Evaluator:** Senior AI/ML Systems Engineer  
**Date:** November 2026  
**Status:** **SUCCESSFUL PROOF OF CONCEPT & ARCHITECTURAL INTEGRATION (ZERO COST: $0.00)**

---

## Executive Summary

To overcome the programmatic 404 inaccessibility of NVIDIA Cosmos3-Nano and the monetary costs of dedicated cloud GPUs, we investigated and successfully integrated **Qwen Image Edit** as a 100% free, zero-cost scenario-generation backend for Perceptron.

### Key Milestones Achieved
1. **Zero Monetary Expenditure ($0.00):** No paid GPU cloud provisioned, no billing accounts activated, no paid third-party tokens (Fal/Replicate) consumed.
2. **Real Programmatic Inference Validated:**
   - **Autonomous Driving (IDD-AW):** Simulated atmospheric fog on real validation frame `FOG_69_00000028.png` in **26.60 seconds**.
   - **Industrial PCB (DeepPCB):** Simulated industrial inspection lighting variations & metallic reflections on `01_PCB__1.jpg` in **17.98 seconds**.
3. **Architectural Integration:** Implemented `QwenImageEditor` inheriting from `BaseScenarioGenerator`, integrated into `UnifiedScenarioManager`, with full mock mode and explicit failure handling (no silent fallback).
4. **Verified Test Suite:** All 7 integration and unit tests passing in `tests/test_scenario_generation.py`.

---

## 1. Official Qwen Resource Investigation & Diagnostic Findings

We audited the official Hugging Face repositories and Spaces for the Qwen Image Edit family:

| Resource | Status | API Availability | Findings / Technical Blockers |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen-Image-Edit`** (Official) | Running | `/infer` exposed | Space decorator defines `@spaces.GPU(duration=120)`. Hugging Face ZeroGPU admission enforces an anonymous allowance check ($2 \times \text{duration} = 240\text{s}$). Anonymous API calls fail admission: `AppError: The requested GPU duration (240s) is larger than the maximum allowed`. |
| **`Qwen/Qwen-Image-Edit-2511`** (Official) | Running | `/infer` exposed | Requests flat 180s ZeroGPU duration and triggers DashScope prompt rewriting which fails without a private `DASH_API_KEY`. |
| **`techfreakworm/qwen-image-editor`** | Offline | None | Failed container build: `ValueError: The current space is in the invalid state: RUNTIME_ERROR`. |
| **`multimodalart/Qwen-Image-Edit-Fast`** | Running | `/infer` exposed | Crashes with CUDA Out-Of-Memory / `RuntimeError` when passed full-resolution (2048x1536) images without pre-scaling. |
| **`Upsampler/qwen-image-edit`** (Verified Working) | **Online & Active** | **`/infer` exposed** | Deploys `Qwen/Qwen-Image-Edit-2511` with dynamic ZeroGPU duration (21s to 27s). When `lora_adapter="None"` is passed, it executes pure base Qwen Image Edit. Automatically scales inputs to ~1MP canvas, preventing VRAM overflow. |

---

## 2. Real Image-to-Image Inference Proof of Concept

Both domains were executed live over the verified Gradio API endpoint with zero monetary cost:

### Test Case A: Autonomous Driving (IDD-AW)
- **Source Image:** `data/processed/idd_aw/images/val/FOG_69_00000028.png` ($2048 \times 1536$)
- **Condition:** Moderate atmospheric fog
- **Prompt:**
  > *"Edit this road scene to simulate moderate atmospheric fog. Preserve the original camera viewpoint, road geometry, vehicles, pedestrians, object positions, and image composition. Reduce distant visibility and contrast realistically. Do not add, remove, or relocate any objects."*
- **Parameters:** `steps=4`, `guidance_scale=1.0`, `seed=42`, `lora_adapter="None"`
- **Latency:** **26.60 seconds**
- **Output Artifact:** `outputs/qwen_poc/driving_qwen_fog.png` ($1184 \times 888$)
- **Comparison Visualization:** `outputs/qwen_poc/driving_comparison.png`
- **Visual Assessment:** Preserved vehicle positions, lane markings, horizon, and trees while applying physically plausible depth-dependent atmospheric attenuation and low-contrast fog.

### Test Case B: Industrial PCB Defect Inspection (DeepPCB)
- **Source Image:** `data/processed/pcb/images/val/01_PCB__1.jpg` ($640 \times 640$)
- **Condition:** Uneven lighting & metallic reflections
- **Prompt:**
  > *"Apply realistic uneven industrial inspection lighting and mild metallic reflections to this PCB image. Preserve every circuit trace, pad, hole, defect, and its exact position. Do not repair, invent, erase, or move any physical features."*
- **Parameters:** `steps=4`, `guidance_scale=1.0`, `seed=42`, `lora_adapter="None"`
- **Latency:** **17.98 seconds**
- **Output Artifact:** `outputs/qwen_poc/pcb_qwen_lighting.png` ($1024 \times 1024$)
- **Comparison Visualization:** `outputs/qwen_poc/pcb_comparison.png`
- **Visual Assessment:** Successfully applied specular reflections and directional shadows across copper traces and substrate without altering circuit geometry.

---

## 3. Ground Truth & Bounding Box Preservation Analysis

> [!IMPORTANT]
> **Scientific Integrity & Annotation Preservation Finding:**
> Generative diffusion models (including Qwen Image Edit and NVIDIA Cosmos) modify pixel values across the entire canvas and rescale images to latent dimensions. Unlike deterministic procedural corruptions (OpenCV/Albumentations) which maintain exact pixel-to-coordinate 1:1 bijection:
> 1. **Non-identity Pixel Resampling:** The generated image resolution differs from the original (e.g., $2048 \times 1536 \to 1184 \times 888$).
> 2. **Subtle Feature Warping:** Minor edge smoothing and sub-pixel shifts occur near high-frequency boundaries.
> 3. **Framework Tagging:** All outputs from `QwenImageEditor` are strictly tagged with `annotation_status="geometry_perturbed"` and include a warning note advising that original YOLO ground truth boxes cannot be directly evaluated without realignment or visual inspection.

---

## 4. Software Architecture Integration

The new backend has been cleanly incorporated into Perceptron's generation module:

1. **`src/generation/qwen_editor.py`:**
   - Implements `BaseScenarioGenerator`.
   - Supports domain-aware structured prompt generation (`QWEN_DRIVING_PROMPTS`, `QWEN_PCB_PROMPTS`).
   - Implements full `mock_mode` for fast unit tests without network overhead.
   - Throws explicit `RuntimeError` upon API failure to prevent silent corruption of experiment results.
2. **`src/generation/manager.py`:**
   - Added `qwen` and `qwen_image_edit` routing to `UnifiedScenarioManager`.
   - Allows users to request `backend="qwen"`.
3. **`src/generation/__init__.py`:**
   - Exports `QwenImageEditor`.
4. **`tests/test_scenario_generation.py`:**
   - Added `test_06_qwen_editor_mock_mode` and `test_07_unified_manager_qwen_routing`.
   - All 7 tests pass in < 2 seconds.

---

## 5. Summary of Generated Artifacts

| File Path | Description |
| :--- | :--- |
| `outputs/qwen_poc/driving_original.png` | Baseline validation frame from IDD-AW |
| `outputs/qwen_poc/driving_qwen_fog.png` | Fog scenario generated via Qwen Image Edit ($0.00 cost) |
| `outputs/qwen_poc/driving_comparison.png` | Labeled side-by-side comparison of driving scene |
| `outputs/qwen_poc/pcb_original.png` | Baseline validation image from DeepPCB |
| `outputs/qwen_poc/pcb_qwen_lighting.png` | Industrial lighting scenario generated via Qwen Image Edit ($0.00 cost) |
| `outputs/qwen_poc/pcb_comparison.png` | Labeled side-by-side comparison of PCB inspection |
| `outputs/qwen_poc/inference_metadata.json` | Detailed execution timings, endpoints, prompts, and parameters |
| `src/generation/qwen_editor.py` | Complete production implementation of the Qwen backend |

