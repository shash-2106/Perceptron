# Training Data Readiness Policy

## 1. Purpose

`assess_dataset_readiness` in [training.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/training.py) and `prepare_dataset` in [graph.py](file:///Users/shash/Downloads/5th_el/Perceptron/src/closed_loop/graph.py) enforce pre-training dataset integrity and coverage before `retrain` executes.

## 2. Fatal Integrity Violations (`status = "FAIL"`, blocks training)

- Empty approved hard-case set (`hard_cases == 0`) or empty training dataset.
- Missing image or YOLO label file for any hard case or clean replay sample.
- Any source-path or SHA-256 overlap with reserved evaluation partitions (`calibration`, `promotion_val`, `final_test`).

## 3. Configurable Coverage Warnings & Bounded Automatic Repair (`status = "WARN"` / `"REPAIRED"`)

- **IDD-AW**: Informed by the validated **49-sequence** autonomous run (`idd-20261202-001000`) and **50-sequence** research run (`IDD-P4-KD50`), `warn_unique_hc_sequences=40` (for full runs; `1` for `<10`-case smoke tests) emits a non-fatal coverage warning if sequence diversity is below target, without rejecting valid datasets.
- **DeepPCB**: Preserves domain-specific policy (`sequence_diverse=False`, `class_balanced_replay=False`, `kd_weight=0.0`, `negative_replay_fraction=0.1`).
- **Bounded Automatic Repair**: When `class_balanced_replay=True` and any domain class has zero representation in `replay`, `prepare_dataset` swaps tail replay slots for rare-class clean images from `train_pool` and sets `readiness.status = "REPAIRED"`.
