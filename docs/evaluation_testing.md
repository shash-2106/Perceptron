
# Evaluation Pipeline — Testing Guide

## 1. Prerequisites

- Python environment configured for the Perceptron project.
- Project dependencies installed.
- PyTorch and Ultralytics installed.
- Access to the relevant model checkpoints.
- Access to the corresponding datasets.

## 2. Dataset Setup

Download or obtain the datasets from the project team.

Expected dataset configurations:

- `domain1_pcb.yaml` — PCB dataset
- `domain2_idd.yaml` — IDD-AW dataset

Each YAML must point to the correct dataset root and contain the appropriate class mappings.

The dataset must contain the split being evaluated (currently `val`).

Ensure that the validation images are not included in the training data used for candidate fine-tuning.

## 3. Run Baseline Evaluation

From the project root:

### PCB

```powershell
python -m evaluation.benchmark `
    --weights "path/to/pcb_best.pt" `
    --config "path/to/domain1_pcb.yaml" `
    --split val `
    --imgsz 640 `
    --batch 16 `
    --output "experiments/pcb/baseline.json" `
    --name "pcb_baseline"
```

### IDD-AW

```powershell
python -m evaluation.benchmark `
    --weights "path/to/idd_best.pt" `
    --config "path/to/domain2_idd.yaml" `
    --split val `
    --imgsz 640 `
    --batch 8 `
    --output "experiments/idd_aw/baseline.json" `
    --name "idd_baseline"
```

Adjust batch size according to available GPU memory.

## 4. Run Candidate Evaluation

Repeat the same evaluation using the fine-tuned checkpoint.

Save the output separately:

- `experiments/pcb/candidate.json`
- `experiments/idd_aw/candidate.json`

Keep the dataset, validation split, image size and evaluation settings identical to the baseline.

## 5. Compare Results

```powershell
python -m evaluation.compare_models `
    --baseline "experiments/pcb/baseline.json" `
    --candidate "experiments/pcb/candidate.json" `
    --output "experiments/pcb/comparison.json"
```

Repeat for IDD-AW.

## 6. Expected Outputs

Each benchmark produces a JSON file containing:

- Experiment metadata
- Checkpoint and dataset configuration hashes
- Evaluation settings
- Software environment versions
- Overall metrics
- Per-class metrics

The comparison output contains absolute and relative changes in precision, recall, mAP@50 and mAP@50–95.

## 7. Important Experimental Controls

1. Use the same original validation dataset for baseline and candidate.
2. Do not include validation images in candidate training.
3. Keep evaluation parameters identical.
4. Preserve baseline checkpoints.
5. Record dataset and checkpoint provenance.
6. Evaluate hard-case robustness separately from original validation performance.

## 8. Testing Without Datasets

Unit tests can be executed without downloading datasets:

```powershell
pytest tests/evaluation/ -v
```

These tests should use synthetic benchmark JSON files and mocked model evaluation.

Passing unit tests confirms software correctness, not model performance.
