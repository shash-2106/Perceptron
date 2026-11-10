# Domain-Agnostic LangGraph Orchestration

Perceptron uses one fixed-policy LangGraph workflow for the two currently demonstrated applications: IDD-AW autonomous-driving perception and PCB defect detection. The graph owns campaign sequencing and persistence; domain adapters provide dataset, transformation, checkpoint, and annotation behavior. There are no adaptive stress-selection or retraining decisions in this commit.

## Architecture

```text
                         CLI / future dashboard client
                                    |
                         Shared campaign configuration
                                    |
                 +------------------v------------------+
                 |      One shared LangGraph graph     |
                 | initialize -> select -> validate    |
                 | -> load -> generate -> infer        |
                 | -> analyze -> adjudicate -> store   |
                 | -> evaluate -> regression -> report |
                 |         conditional iteration       |
                 +------------------+------------------+
                                    |
                       DomainAdapter contract
                          /              \
             DrivingAdapter              PCBAdapter
             IDD-AW YAML/checkpoint       PCB YAML/checkpoint
             fog/rain/glare/...           lighting/reflections/...
                          \              /
                 CoreGenerator / YOLODetector / VLMJudge
                      matcher / HardCaseStore
                    paired diagnostics / regression gate
```

`src/agent/orchestration.py` defines the graph once. Nodes receive serializable state and call only the selected `DomainAdapter`; there are no domain-specific dataset paths, class mappings, checkpoint choices, or transform names in the graph implementation. The older `src/agent/graph.py` remains the separate LLM-driven interactive workflow; it is not duplicated or used as the fixed campaign runner.

## Adapter contract and adding a domain

`src/agent/adapters/base.py` defines `DomainAdapter` and the shared `YoloDomainAdapter` for the repository's YOLO-style dataset format. `DrivingAdapter` and `PCBAdapter` supply defaults for dataset YAML, checkpoint, supported transformations, and inherit the shared execution contract:

- `validate_config` / `get_dataset_info`
- `get_available_transformations`
- `generate_scenarios`
- `load_detector` / `run_inference`
- `analyze_failures` / `adjudicate_failures`
- `persist_hard_cases` / `evaluate_results`

To add another application, implement this contract and register its adapter by domain name when calling `build_perception_campaign_graph`. Implement or override annotation parsing and metric compatibility if its dataset does not use YOLO labels. The shared graph should not be changed to add domain-specific branches.

## State and workflow

`AgentCampaignState` in `src/agent/orchestration_state.py` contains JSON-compatible campaign options, current iteration, adapter name, dataset metadata, image paths, detections, analyses, adjudications, storage/evaluation/regression results, errors, warnings, stage statuses, and iteration history. It stores no model instances, image arrays, or other large binary data.

Graph stages run in this order:

1. Initialize and validate the shared campaign configuration; load prior history for resumption.
2. Select the adapter by domain and validate its dataset, split, transformation set, and checkpoint.
3. Load the detector and check its class mapping against the dataset YAML.
4. Generate samples with the existing `CoreGenerator`.
5. Run inference on both source and transformed image with the existing `YOLODetector`.
6. Compare predictions to paired YOLO annotations using `match_detections`.
7. Optionally request VLM adjudication.
8. Store only VLM-confirmed, storage-eligible cases through `HardCaseStore`.
9. Report paired per-image diagnostics; run the regression gate only when both compatible benchmark reports are supplied.
10. Persist an iteration summary and use a conditional edge to continue or finalize.

Each graph node is visible as an actual LangGraph stream update. Node exceptions record the failing stage and route to a persisted failure summary. Missing annotations produce an explicit unavailable analysis, never an inferred detection failure. Campaign outputs are under `<output-dir>/<campaign-id>/`, with `orchestration_config.json`, the generator's `campaign_config.json` and `generation_history.json`, shared `campaign_history.json`, generated images, and `final_report.json`.

## Shared services and safety

- **Generation:** Existing `CoreGenerator` and `ProceduralScenarioGenerator`; no duplicate image transforms.
- **Detection:** Existing `YOLODetector`; checkpoint names are compared with configured dataset classes before inference.
- **Failure analysis:** Existing deterministic `match_detections` and `VLMJudge`.
- **VLM:** Disabled by default. `--enable-vlm` opts into `GroqVLMAdjudicator` and requires `GROQ_API_KEY`.
- **Hard-case persistence:** Existing `HardCaseStore`; it is invoked only for eligible `verified_failure` results without a human-review flag. Deterministic candidates alone are never stored as verified.
- **Human annotation approval:** Inherited labels remain marked `inherited_needs_visual_review`. Automatic discovery and VLM adjudication do not mark labels human-approved or export them for retraining.
- **Evaluation:** Per-image source/transformed failure counts are diagnostic results, not mAP. As the current detector is a fixed checkpoint and no candidate model is trained here, no model improvement is claimed.
- **Regression:** `evaluate_regression` runs only when both compatible `--baseline-benchmark` and `--candidate-benchmark` reports are passed. Its PASS/FAIL/INVALID result is separate from campaign execution status.

The shared YOLO adapter accepts `domain_options` as JSON with optional `conf_threshold`, `iou_threshold`, and `device` detector settings. Domain-specific additions belong in adapter-owned validation and execution.

## CLI

Driving IDD-AW:

```powershell
python -m scripts.run_perceptron_agent --domain driving --config configs/domain2_idd.yaml --objective improve_robustness --max-iterations 3 --images-per-iteration 5 --transforms fog rain glare --seed 42 --output-dir artifacts/agent_campaigns
```

PCB:

```powershell
python -m scripts.run_perceptron_agent --domain pcb --config configs/domain1_pcb.yaml --objective discover_failures --max-iterations 3 --images-per-iteration 5 --transforms lighting_variations reflections blur --seed 42 --output-dir artifacts/agent_campaigns
```

The PCB YAML and checkpoint (`experiments/domain1_pcb/best.pt`) are present in this repository. The configured PCB image dataset is not currently present at `data/processed/pcb`; a real PCB campaign therefore stops at dataset validation until the split is installed. `--checkpoint` may override the adapter default; the override must match the YAML class mapping. Use `--dataset-split` for a configured split, `--severity` for transformation intensity, and `--domain-options` for the detector settings above. The CLI prints real node updates from `graph.stream(..., stream_mode="updates")` and exits non-zero on configuration, execution, partial-generation, or regression failure.

## Tests and limitations

Run all repository tests:

```powershell
python -m pytest -q
```

Or run focused graph tests:

```powershell
python -m pytest -q tests/test_agent_orchestration.py
```

Both adapters are exercised through the same compiled graph with isolated test datasets and mocked detector inference. Real inference still requires a valid checkpoint and installed dataset. Procedural images inherit source coordinates, but weather/occlusion may make labels ambiguous; the pipeline reports candidate diagnostics and does not compute dataset-level mAP from those unapproved labels. No automatic retraining, adaptive transformation selection, or dashboard integration is implemented.
