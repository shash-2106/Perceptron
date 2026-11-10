# Commit 3: Adaptive IDD-AW Agent Evidence

## What changed

The existing `build_perception_campaign_graph` now makes an adaptive decision
between iterations using the existing adapter, generator, detector, failure
analysis, and evaluator contracts. The first iteration uses the configured
transformations; later iterations use a validated policy decision. Decisions
and iteration outcomes are retained in campaign history.

The policy compares paired source/transformed matcher counts and derives
precision, recall, F1, and false positives per ground-truth object from labeled
pairs. It does not compute mAP. When paired evidence is unavailable or weak, the
policy explores supported conditions rather than treating missing values as
zero. This is diagnostic evidence, not proof of model improvement.

The graph also writes a versioned dashboard snapshot and event stream:

- `metadata/dashboard_campaign.json` — versioned campaign snapshot.
- `metadata/events.jsonl` — append-only campaign event records.

These are a data contract for dashboard consumers. The existing Streamlit app
has not yet been updated to read this contract.

## Verified inputs and environment

The campaigns used the actual IDD-AW validation split and its labels:

| Split | Images | Label files | YOLO annotations | Unlabeled images |
|---|---:|---:|---:|---:|
| train | 3,430 | 3,430 | 30,220 | 0 |
| val | 475 | 475 | 4,153 | 0 |
| test | Not configured/present | — | — | — |

All inspected annotations had valid class IDs and normalized boxes. The detector
was `iddaw_yolov8m_baseline/weights/best.pt`, a 52,033,810-byte Ultralytics
detection checkpoint with the same seven classes as the data configuration:
`car`, `motorcycle`, `rider`, `person`, `bus`, `truck`, and `auto_rickshaw`.
The recorded SHA-256 is
`777f5111d98d4d62612049c9d3ffe1d13171335524ebaa388fddf70640bda9c4`.

The environment was Python 3.13.0, PyTorch 2.15.0+cpu, and Ultralytics
8.4.204. CUDA was unavailable, so real campaigns used CPU inference. The
environment inventory is at
[`00_environment/idd_aw_environment.json`](../artifacts/commit3_adaptive_experiments/00_environment/idd_aw_environment.json).

## Real campaign results

Each campaign completed with no graph errors or generation failures. The
campaign directories contain the graph-produced final report, history,
configuration, dashboard snapshot, events, and generated scenario images.

| Objective / run | Iterations | Generated scenarios | Result |
|---|---:|---:|---|
| Smoke: `c3-smoke-iddaw-20261110` | 2 / 2 | 3 | Completed; selected `occlusion` for iteration 2. |
| `improve_robustness`: `c3-robustness-iddaw-20261110` | 10 / 10 | 11 | Completed; explored supported conditions and persisted nine adaptive decisions. |
| `discover_failures`: `c3-discovery-iddaw-20261110` | 4 / 4 | 5 | Completed; selected `rain` based on observed failure patterns, then explored `glare`. |

Per-run evidence:

- [Smoke report](../artifacts/commit3_adaptive_experiments/01_smoke_test/c3-smoke-iddaw-20261110/final_report.json) and [smoke log](../artifacts/commit3_adaptive_experiments/01_smoke_test/campaign.log).
- [Robustness report](../artifacts/commit3_adaptive_experiments/02_robustness/c3-robustness-iddaw-20261110/final_report.json) and [robustness log](../artifacts/commit3_adaptive_experiments/02_robustness/campaign.log).
- [Failure-discovery report](../artifacts/commit3_adaptive_experiments/03_failure_discovery/c3-discovery-iddaw-20261110/final_report.json) and [failure-discovery log](../artifacts/commit3_adaptive_experiments/03_failure_discovery/campaign.log).

The smoke run generated `fog` and `rain` scenarios in iteration 1 and
`occlusion` in iteration 2; inference and failure analysis completed for all
three. For iteration 1, two source/transformed pairs contained 51 ground-truth
objects: source counts were 21 TP, 6 FP, and 30 FN; transformed counts were
18 TP, 4 FP, and 33 FN. The paired diagnostic degradation score was `0.036447`.
For the single `occlusion` pair, source and transformed counts were both 4 TP,
4 FP, and 2 FN. These small, sampled results are not benchmark mAP and must not
be interpreted as a model improvement claim.

The transformed images inherit source annotations and are marked
`inherited_needs_visual_review`. Weather, lighting, and occlusion may alter
image content; therefore, these labels are not confirmed ground truth without
visual review. The paired statistics should be treated as candidate diagnostics
only.

## Optional stages and curation limitation

VLM adjudication and hard-case persistence were explicitly skipped, and the
regression gate was unavailable because no compatible candidate/baseline
benchmark pair was supplied. No external VLM service was called. Consequently,
these campaigns did not produce VLM-confirmed or human-approved hard cases.
Dataset curation, export, and retraining were not run; there was no human
approval input to authorize an export. In particular, VLM confirmation alone
would not constitute human annotation approval. Do not use the inherited labels
as approved training data.

## Reproduce the campaigns

Run from the repository root in an environment with the local IDD-AW dataset
and checkpoint installed. These commands do not opt in to an external VLM:

```powershell
python -m scripts.run_perceptron_agent --domain driving --config configs/domain2_idd.yaml --dataset-split val --objective improve_robustness --campaign-id c3-smoke-iddaw-20261110 --max-iterations 2 --images-per-iteration 1 --transforms fog rain --seed 42 --severity 0.5 --output-dir artifacts/commit3_adaptive_experiments/01_smoke_test --checkpoint iddaw_yolov8m_baseline/weights/best.pt

python -m scripts.run_perceptron_agent --domain driving --config configs/domain2_idd.yaml --dataset-split val --objective improve_robustness --campaign-id c3-robustness-iddaw-20261110 --max-iterations 10 --images-per-iteration 1 --transforms fog rain --seed 42 --severity 0.5 --output-dir artifacts/commit3_adaptive_experiments/02_robustness --checkpoint iddaw_yolov8m_baseline/weights/best.pt

python -m scripts.run_perceptron_agent --domain driving --config configs/domain2_idd.yaml --dataset-split val --objective discover_failures --campaign-id c3-discovery-iddaw-20261110 --max-iterations 4 --images-per-iteration 1 --transforms fog rain --seed 42 --severity 0.5 --output-dir artifacts/commit3_adaptive_experiments/03_failure_discovery --checkpoint iddaw_yolov8m_baseline/weights/best.pt
```

The evidence directory is ignored by `.gitignore` because it contains
dataset-derived generated images and local run artifacts. The JSON reports and
logs remain available in the local workspace; they are not included in the
source commit.

## Validation

The dedicated shared-graph validation suite and complete repository suite were
run after the implementation:

```text
python -m pytest tests/agentic_validation -v
32 passed, 1 skipped

python -m pytest -q
238 passed, 8 skipped
```
