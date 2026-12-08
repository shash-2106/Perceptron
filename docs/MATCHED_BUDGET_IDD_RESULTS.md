# IDD-AW Matched-Budget Policy Comparison

## Scope

This experiment compares three stress-condition selection policies, all starting
from the same `idd-base` checkpoint and seed (`42`):

- Fixed: deterministic round-robin selection.
- Random: deterministic seeded random selection.
- Adaptive: the existing evidence-driven adaptive policy.

The eligible discovery pool was identical across arms: `3,430` images with
fingerprint
`1f498ffd7f8a1e7af3fdd2a7bddd034300edb47469752a68b52ef7900009cbed`.
Each arm used three iterations, eight images per iteration, and a total
discovery budget of `40` scenarios.

## Training controls

Each arm used the frozen configuration in
`configs/person1_frozen_idd_training_eval.yaml`:

- 10 epochs, image size 640, batch/nbs 8.
- SGD, `lr0=0.001`, momentum 0.9, freeze 10, AMP disabled.
- 40 generated cases, the same 40 clean replay images, and the same 12-image
  disjoint validation set per arm.
- Candidate artifact: Ultralytics `train/weights/last.pt`.

The full provenance, telemetry, and checkpoint hashes are in
`artifacts/matched_budget/policy_comparison.json`.

## Regression results

The candidates were evaluated on the frozen `phase2-idd-v1` held-out manifest
using the common regression gate. Baseline stressed F1 was `0.6522`; the gate
requires at least `+0.01` stressed-F1 improvement.

| Arm | Clean F1 | Stressed F1 | Change vs. baseline | Gate |
|---|---:|---:|---:|---|
| Fixed | 0.6855 | 0.6554 | +0.0032 | FAIL |
| Random | 0.6740 | 0.6584 | +0.0062 | FAIL |
| Adaptive | 0.6886 | 0.6580 | +0.0058 | FAIL |

The complete before/after metrics, recovery counts, gate checks, and SHA-256
values are in `artifacts/matched_budget/regression_evaluation.json`.

## Interpretation and limitations

All three arms completed the matched-budget protocol, but none met the frozen
promotion threshold. This run therefore does not demonstrate adaptive
superiority. It is a single-seed result and should be reported as inconclusive
or negative evidence rather than as a failure of the orchestration or training
pipeline.

The generated images, datasets, model weights, caches, and run databases remain
under `artifacts/` and are intentionally ignored by Git. The committed source
code and this summary preserve the reproducibility entry points without adding
large binary artifacts to the repository.
