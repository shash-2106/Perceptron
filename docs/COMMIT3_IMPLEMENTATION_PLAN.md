# Commit 3 Implementation Plan

## Verified current implementation

Commit 1 provides `CoreGenerator` in `src/generation/core_generator.py`. It resolves
the selected YAML split, indexes readable images, samples deterministically, calls
`ProceduralScenarioGenerator.generate`, records attempts and metadata, and supports
per-call transformation selection. The driving transformation set is
`fog`, `rain`, `glare`, `low_light`, and `occlusion`; the stress engine accepts
severity in `[0.1, 1.0]` (it clips out-of-range values, so this commit will validate
instead of relying on clipping).

Commit 2 provides one compiled graph in `src/agent/orchestration.py`,
`AgentCampaignConfig` / `AgentCampaignState` in
`src/agent/orchestration_state.py`, and `DrivingAdapter` in
`src/agent/adapters/driving.py`. The graph runs adapter validation, detector
loading, generation, paired inference, failure matching, optional adjudication,
hard-case persistence, diagnostic evaluation, optional regression, iteration
history, and a final report. It currently reuses the configured transformations
every iteration and does not choose stressors from measured results.

The actual IDD-AW workspace has 3,430 train images and 475 validation images.
All counted images have matching `.txt` labels. `configs/domain2_idd.yaml` maps
seven classes (`car`, `motorcycle`, `rider`, `person`, `bus`, `truck`, and
`auto_rickshaw`). `iddaw_yolov8m_baseline/weights/best.pt` exists (52,033,810
bytes) and loads as a seven-class Ultralytics detection model with the same class
mapping. PCB is explicitly out of scope.

## Existing teammate APIs to reuse

- `VLMJudge.evaluate(image, predictions, ground_truth, image_id=None)` performs
  deterministic matching and optionally calls its configured adjudicator.
  `GroqVLMAdjudicator` requires `GROQ_API_KEY`; the campaign will not send dataset
  images to that external service unless explicitly configured by the operator.
- `match_detections(predictions, ground_truth, ...)` returns deterministic
  per-image matches and failure categories. It is not a benchmark mAP evaluator.
- `HardCaseStore.save_case(...)` revalidates and stores confirmed cases in SQLite
  with image artifacts. The current CLI injects it only with VLM opt-in. The
  graph will retain explicit skip results when the VLM/store is unavailable and
  preserve human-review/approval metadata.
- `DatasetCurator.curate(DatasetQuery(...))` and
  `YOLODatasetExporter.export(dataset_split, output_dir, class_names)` support
  explicit reviewed-case curation/export; no automatic export or training will
  be introduced.
- `evaluate_model(weights_path, data_yaml, split, ...)` produces benchmark
  overall/per-class precision, recall, and mAP. `run_benchmark(...)` persists
  a benchmark report. `evaluate_regression(baseline, candidate, ...)` is only
  appropriate with compatible benchmark reports. Its default mAP keys currently
  differ in case from `evaluate_model` output (`map50` vs `mAP50`); Commit 3 will
  add a regression test and ensure compatibility without claiming improvement
  from diagnostic paired metrics.
- `ProceduralScenarioGenerator.generate(...)` is the generator used by
  `CoreGenerator`; it writes real transformed images and metadata. No second
  corruption engine will be added.
- `src/dashboard/app.py` is a single Streamlit dashboard with dual objective
  views and currently reads the legacy stress benchmark CSV and image folders.
  It does not consume shared orchestration JSON or expose an HTTP API.
  `ExperimentStore` is a separate SQLite store for the older interactive graph;
  the shared perception graph currently owns JSON campaign artifacts. Commit 3
  will publish a versioned JSON/JSONL interface next to those artifacts rather
  than fork the old interactive campaign store or build another dashboard.

## Files to modify or add

- Modify `src/agent/orchestration.py` and `src/agent/orchestration_state.py` to
  place adaptive decision/validation nodes in the existing graph, retain the
  initial configured transformations, apply each later decision, and persist
  decision history.
- Modify `src/agent/adapters/base.py` and `src/generation/core_generator.py` so
  the existing generator accepts a validated per-iteration severity and
  transformations without replacing the graph or generator.
- Add `src/agent/adaptive_policy.py` for paired metric aggregation, transparent
  degradation scoring, objective-aware candidate selection, severity adjustment,
  missing-data reporting, and decision schema validation.
- Add `src/agent/dashboard_contract.py` for versioned campaign events, normalized
  campaign snapshots, and retrieval by safe campaign ID; the graph will write
  these artifacts and tests will validate incomplete/failed-stage behavior.
- Extend the existing CLI only where needed for reproducible adaptive runs and
  service opt-in. Do not alter PCB behavior or add unsupported driving
  transformations.
- Add focused tests for policy, graph routing, optional service outcomes,
  dashboard serialization/retrieval, regression compatibility, and preservation
  of existing Commit 1/2 behavior.
- Add `docs/COMMIT3_ADAPTIVE_AGENT.md`, update the project README, and populate
  `artifacts/commit3_adaptive_experiments/` with actual experiment configuration,
  logs, and reports. Large original/generated image files remain in their normal
  artifact locations and are referenced rather than copied.

## Adaptive policy

Use the adapter's existing source/transformed detections and ground-truth matches.
Aggregate only analyses with available labels. Derive per-image and aggregate
precision, recall, and F1 from one-to-one class-correct matches and explicitly
record unavailable metrics (including mAP, which the paired matcher does not
calculate). Score degradation as a weighted mean of available positive
source-minus-transformed drops (recall 0.35, precision 0.20, F1 0.35, and
increased false positives per ground-truth object 0.10), renormalizing over
metrics that exist.
Scores remain in `[0, 1]`; the report also carries each component and the valid
sample count.

`improve_robustness` exploits conditions with the highest measured degradation,
with deterministic coverage exploration if evidence is absent or weak.
`discover_failures` prioritizes unseen failure categories and under-tested
conditions; it retains exploration when annotations or failure evidence are
insufficient. Avoid repeats where an untested supported condition exists;
targeted retesting is allowed after coverage when actual evidence justifies it.
Severity is clipped by validation to the engine's supported range, adjusted in
small deterministic steps only when preceding results justify a change.
Transformation combinations are not selected as a distinct policy action: the
current generator executes each requested condition as a separate sample group,
not a combined corruption.

Every decision records the metrics and patterns considered, supported candidates,
selection, severity, explanation, objective, explore/exploit mode, evidence
sufficiency, timestamp, seed, and deterministic tie-break information. A
decision is computed from the just-completed iteration before the next
generation node; the final requested iteration does not trigger a phantom next
selection.

## Experiments and evidence

Run a short real smoke campaign first, then a 10-iteration robustness campaign
and a separate smaller failure-discovery campaign with the verified IDD-AW
config/checkpoint. Use the existing detector and procedural engine, cap inference
to sequential CPU or another explicitly selected available device, and do not
enable external VLM calls by default. Preserve completed iterations and errors
if a campaign cannot finish.

The requested evidence folder will contain environment/checkpoint/data inventory,
per-run configs and logs, graph-produced campaign reports/history/decisions,
service outcomes, evaluation/regression status, and a dashboard-ready campaign
snapshot. Reports must distinguish diagnostic paired counts from benchmark
metrics and explicitly mark VLM, hard-case persistence, or regression as skipped
or unavailable when their prerequisites are not enabled.
