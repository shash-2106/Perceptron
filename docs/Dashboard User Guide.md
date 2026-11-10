# Perceptron

## Adaptive Perception Stress-Testing for Autonomous Driving

Perceptron is an adaptive perception-testing framework designed to evaluate how autonomous-driving object detection systems behave under adverse environmental conditions.

It generates transformed driving scenarios, runs YOLO inference on original and transformed images, analyses available detection evidence, and uses an adaptive policy to select subsequent testing conditions.

| Project detail | Current implementation |
|---|---|
| Application domain | Autonomous driving |
| Dataset | IDD-AW |
| Object detector | YOLOv8 |
| Orchestration | LangGraph |
| Dashboard | Streamlit |
| Campaign service | Local HTTP API |
| Current focus | IDD-AW driving perception |

> **Important:** Perceptron is currently an adaptive testing and diagnostic framework. A completed campaign does not automatically prove overall model robustness, confirm every candidate failure, update model weights or demonstrate model improvement.

---

# 1. Problem Statement

Object detection systems used in autonomous driving may perform well under normal conditions but become less reliable when exposed to challenging environmental conditions.

Examples include:

- Fog
- Rain
- Glare
- Low-light conditions
- Occlusion

Traditional testing approaches often evaluate a fixed set of environmental conditions. Perceptron introduces a feedback-driven approach in which observations from previous tests influence the selection of subsequent testing conditions.

The objective is to make perception stress-testing more systematic, adaptive, reproducible and interpretable.

# 2. Project Objectives

The main objectives of Perceptron are:

1. Generate adverse-condition driving scenarios.
2. Run object detection on original and transformed images.
3. Compare detector predictions using available annotations.
4. Identify potential detection failures.
5. Calculate paired diagnostic metrics.
6. Adapt subsequent testing conditions based on recorded evidence.
7. Maintain campaign history and experimental reports.
8. Provide an interactive dashboard for configuring and monitoring experiments.

# 3. Overall Workflow

Perceptron follows a closed-loop testing approach:

**Generate → Infer → Analyse → Evaluate → Adapt → Repeat**

```text
                  IDD-AW Dataset
                        |
                        v
                Select Source Images
                        |
             +----------+----------+
             |                     |
             v                     v
        Original Image       Scenario Generator
             |               Fog / Rain / Glare
             |               Low Light / Occlusion
             |                     |
             v                     v
        YOLO Inference       Transformed Image
             |                     |
             |                YOLO Inference
             |                     |
             +----------+----------+
                        |
                        v
                Detection Matching
                        |
                        v
                Failure Analysis
                        |
                        v
                 Paired Evaluation
                        |
                        v
                 Adaptive Policy
                        |
                        v
             Select Next Test Condition
                        |
                        v
                  Next Iteration
                        |
                        v
               Final Campaign Report
```

The system evaluates the detector on sampled original and transformed images. The resulting evidence is used to guide further testing.

This process helps identify potentially challenging environmental conditions and examples that deserve further investigation.

# 4. Main System Components

## 4.1 Core Scenario Generator

The scenario generation component is implemented through `CoreGenerator` in:

```text
src/generation/core_generator.py
```

Its responsibilities include:

- Resolving the configured dataset split.
- Indexing readable source images.
- Sampling images deterministically.
- Calling the existing procedural scenario generator.
- Applying selected transformations.
- Recording generation attempts and metadata.
- Supporting per-iteration transformation selection.

The current driving transformations are:

| Transformation | Purpose |
|---|---|
| `fog` | Simulates foggy visibility conditions. |
| `rain` | Simulates adverse rainy conditions. |
| `glare` | Simulates challenging bright-light conditions. |
| `low_light` | Simulates reduced-light visibility. |
| `occlusion` | Introduces visual obstruction. |

The generator accepts severity in the range `[0.1, 1.0]`.

Transformations are executed as separate scenario groups. The adaptive policy does not currently select combined corruptions as a distinct action.

## 4.2 Shared LangGraph Orchestration

The shared graph is implemented in:

```text
src/agent/orchestration.py
```

Campaign configuration and state are defined in:

```text
src/agent/orchestration_state.py
```

The graph coordinates the complete campaign workflow, including:

- Campaign initialization.
- Domain adapter selection.
- Dataset validation.
- Detector loading.
- Scenario generation.
- Source and transformed inference.
- Detection matching.
- Failure analysis.
- Optional adjudication.
- Optional hard-case persistence.
- Paired evaluation.
- Optional regression evaluation.
- Adaptive decision-making.
- Iteration history persistence.
- Final report generation.

The orchestration layer is designed to be independent of application-specific logic. Domain adapters provide the dataset, generator, detector and evaluation behavior.

The current end-to-end demonstrated domain is autonomous driving with IDD-AW.

## 4.3 Driving Adapter

Implemented in:

```text
src/agent/adapters/driving.py
```

The driving adapter connects the shared graph to the IDD-AW dataset and its perception-testing components.

It provides the driving-specific functionality required by the orchestration graph, including configuration validation, scenario generation, detector inference, failure analysis and evaluation.

## 4.4 Adaptive Policy

Implemented in:

```text
src/agent/adaptive_policy.py
```

The adaptive policy uses previous iteration results to select the next supported testing condition.

It supports two objectives:

### Improve Robustness

The policy prioritizes conditions with stronger measured degradation in paired diagnostic metrics.

When evidence is absent or insufficient, it explores an untested supported condition.

### Discover Failures

The policy prioritizes unseen failure categories and under-tested conditions.

When annotation or failure evidence is insufficient, it retains exploration rather than making unsupported conclusions.

### Exploration and Exploitation

- **Exploration:** Tests an untested supported condition when evidence is insufficient or weak.
- **Exploitation:** Prioritizes a condition with stronger recorded degradation or failure-pattern evidence.

The policy records its decision, selected transformation, severity, objective, reason, evidence, evidence sufficiency and deterministic tie-breaking information.

Severity adjustments are deterministic and remain within the generator's supported range.

The adaptive policy changes the testing sequence. It does not train or update YOLO model weights.

## 4.5 Detection Matching and Failure Analysis

The shared detection matcher compares YOLO predictions against available ground-truth annotations.

It identifies potential:

- True positives.
- False positives.
- False negatives.
- Wrong-class detections.
- Localization errors.
- Duplicate detections.

Matching is deterministic and uses a fixed IoU threshold of `0.50`.

The matcher provides per-image diagnostic analysis. It is not a benchmark mAP evaluator.

## 4.6 Paired Evaluation

The paired evaluator compares the detector's performance on original and transformed images.

It aggregates available matching results and calculates:

- Precision.
- Recall.
- F1-score.
- Detection counts.
- Per-class diagnostics where available.
- Failure-pattern evidence.
- Valid sample counts.

The adaptive policy uses the available paired evidence to guide subsequent testing.

**Important:** The paired evaluator does not calculate mAP50 or mAP50-95. These metrics require a separate benchmark/evaluation process.

## 4.7 Optional VLM and Hard-Case Components

The graph supports optional VLM adjudication and hard-case persistence.

The VLM integration includes `VLMJudge` and the optional `GroqVLMAdjudicator`.

The Groq integration requires:

```text
GROQ_API_KEY
```

External image submission is not enabled by default and requires explicit operator configuration.

The hard-case store can preserve eligible cases in SQLite with associated image artifacts.

These capabilities must be interpreted according to their actual execution status. A skipped or unconfigured stage does not represent a confirmed failure.

Human-reviewed curation and dataset export are separate operations. The campaign does not automatically export candidates or retrain the detector.

## 4.8 Benchmark and Regression Evaluation

The project includes separate benchmark evaluation functionality.

The benchmark evaluator can calculate:

- Precision.
- Recall.
- mAP50.
- mAP50-95.
- Per-class metrics.

A regression gate can compare compatible baseline and candidate benchmark reports.

Campaign paired diagnostics cannot replace these benchmark reports.

If the required benchmark reports are not supplied, regression status must be recorded as unavailable or skipped rather than reported as a successful comparison.

---

# 5. Dataset and Model Configuration

## 5.1 IDD-AW Dataset

The recorded local workspace inventory contains:

| Dataset split | Images |
|---|---:|
| Training | 3,430 |
| Validation | 475 |

All counted images have matching `.txt` label files in the recorded inventory.

The dataset configuration is:

```text
configs/domain2_idd.yaml
```

The seven configured object classes are:

1. `car`
2. `motorcycle`
3. `rider`
4. `person`
5. `bus`
6. `truck`
7. `auto_rickshaw`

The Campaign Runner uses the configured validation split.

## 5.2 YOLO Checkpoint

The configured driving checkpoint is:

```text
iddaw_yolov8m_baseline/weights/best.pt
```

The checkpoint was verified to load as a seven-class Ultralytics detection model with the same class mapping as the dataset configuration.

The current dashboard MVP fixes the dataset configuration, validation split, checkpoint and CPU device.

Confidence and NMS thresholds can be configured through the Campaign Runner.

---

# 6. Installation and Setup

The following commands are for Windows PowerShell.

Run them from the project repository root.

## 6.1 Create a Virtual Environment

If the environment does not already exist:

```powershell
python -m venv .venv
```

## 6.2 Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 6.3 Verify Required Resources

Ensure the following resources are available:

```text
configs/domain2_idd.yaml
iddaw_yolov8m_baseline/weights/best.pt
```

Also verify that the dataset YAML resolves to the expected IDD-AW validation images and corresponding labels.

---

# 7. Running the Dashboard

The dashboard uses two local processes:

1. Backend campaign service.
2. Streamlit frontend.

Both must be running for the complete Campaign Runner functionality.

## 7.1 Start the Backend

Open the first PowerShell terminal:

```powershell
$RepoRoot = (git rev-parse --show-toplevel).Trim()
Set-Location $RepoRoot

.\.venv\Scripts\python.exe -m src.dashboard.campaign_service
```

Keep this terminal running.

The backend manages:

- Configuration validation.
- Campaign creation.
- Background graph execution.
- Campaign status.
- Event persistence.
- Iteration history.
- Final report generation.

The default API address is:

```text
http://127.0.0.1:8765
```

## 7.2 Start Streamlit

Open a second PowerShell terminal:

```powershell
$RepoRoot = (git rev-parse --show-toplevel).Trim()
Set-Location $RepoRoot

.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open the dashboard:

```text
http://127.0.0.1:8501
```

A successful backend connection is indicated by the Campaign API connected status.

The optional API URL override is:

```powershell
$env:PERCEPTRON_API_URL = 'http://127.0.0.1:8765'
```

The API is intended for local development. Do not expose it to an untrusted network.

---

# 8. Running an Adaptive Campaign

## 8.1 Recommended Demonstration Configuration

| Setting | Value |
|---|---|
| Domain | Driving / IDD-AW |
| Objective | `improve_robustness` |
| Maximum iterations | 2 |
| Images per iteration | 1 |
| Initial transformations | `fog`, `rain` |
| Initial severity | 0.5 |
| Random seed | 42 |
| Device | CPU |
| Confidence threshold | 0.25 |
| YOLO NMS threshold | 0.45 |
| Dataset configuration | `configs/domain2_idd.yaml` |
| Checkpoint | Configured IDD-AW checkpoint |

The domain, dataset configuration, validation split, checkpoint and CPU device are fixed by the current dashboard implementation.

The first iteration can generate one scenario per selected transformation for the requested image count. Actual generated counts may differ if scenario generation fails.

## 8.2 Validate Configuration

Click **Validate Configuration**.

The backend checks:

- Campaign configuration.
- Supported domain.
- Dataset configuration.
- Validation split.
- Image and label paths.
- Checkpoint availability.
- Supported transformations.
- Detector options.

Validation success confirms that the available configuration and resource checks passed.

It does not yet load the detector, run inference, verify transformed annotations or establish model accuracy.

## 8.3 Start Campaign

Click **Start Campaign**.

The backend creates a persistent campaign record and starts the shared LangGraph workflow in a background worker.

The dashboard receives a campaign ID and retrieves the actual campaign status and event history.

## 8.4 Monitor Execution

The workflow grid displays real graph-stage events.

The campaign may execute:

1. Campaign initialization.
2. Driving adapter selection.
3. Dataset and configuration validation.
4. YOLO model loading.
5. Scenario generation.
6. Source and transformed inference.
7. Detection matching and failure analysis.
8. Optional VLM adjudication.
9. Optional hard-case storage.
10. Paired evaluation.
11. Optional benchmark regression.
12. Adaptive condition selection.
13. Iteration persistence.
14. Final report generation.

Optional stages may be skipped when their prerequisites are unavailable or disabled.

The final requested iteration does not execute an additional adaptive decision.

## 8.5 Review Campaign Results

After execution:

- Review campaign status.
- Inspect completed iterations.
- Compare source and transformed metrics.
- Review adaptive decisions.
- Inspect candidate failures.
- Check errors and warnings.
- Download the final report.

---

# 9. Dashboard Sections

The Streamlit dashboard is a single top-to-bottom page.

## Campaign Runner

The main campaign interface. It validates configuration, starts the shared graph, displays live workflow events and presents campaign evidence.

## Campaign Outcome and Paired Evaluation

Summarizes campaign status and diagnostic results.

It displays paired precision, recall and F1 where valid labels and predictions exist.

The valid-pair count should always be considered when interpreting metrics.

## Adaptive Testing Decisions

Displays the next selected condition, severity, strategy, reason and available evidence.

The policy's evidence sufficiency and confidence are metadata, not statistically calibrated probabilities.

## Candidate Failures

Displays available original and transformed images, annotations, predictions and matching results.

Candidate failures require visual review because transformed images inherit source labels.

## Campaign History

Allows previously persisted campaigns to be reopened.

Opening a campaign retrieves its saved data and does not launch another experiment.

If the backend restarts during execution, a campaign may be marked interrupted. Completed iterations remain persisted. Resume requires the original campaign ID and exactly matching saved configuration.

Pause and cancel controls are unavailable because the current graph has no safe interruption boundary during detector inference.

## Adverse Condition Stress Benchmark

Displays existing benchmark CSV results and environmental-slice comparisons.

This is separate from the currently running Campaign Runner experiment. Starting a new campaign does not automatically regenerate the benchmark CSV.

## Perception Lab

Provides single-image stress testing.

The user selects a validation image, chooses a visual transformation and severity, and runs YOLO inference.

It does not launch the multi-iteration campaign graph or calculate campaign-level paired metrics.

## Legacy Failure Visualization Gallery

Displays existing failure-related image files.

It is not the campaign hard-case store, verified-failure queue, dataset exporter or retraining interface.

## Advanced Campaign Details

Provides technical records such as raw configuration, graph events, detection structures, matcher outputs, iteration history and the full campaign report.

---

# 10. Evaluation Metrics

## True Positive (TP)

A prediction correctly matched to a labelled object with the required class and sufficient bounding-box overlap.

## False Positive (FP)

A prediction that is not counted as a correct match.

## False Negative (FN)

A labelled object that was not correctly detected.

## Precision

```text
Precision = TP / (TP + FP)
```

Measures the proportion of counted predictions that are correct.

## Recall

```text
Recall = TP / (TP + FN)
```

Measures the proportion of labelled objects successfully detected.

## F1-score

```text
F1 = 2 * Precision * Recall / (Precision + Recall)
```

Combines precision and recall.

## Intersection over Union (IoU)

```text
IoU = Intersection Area / Union Area
```

The paired matcher uses a fixed matching IoU threshold of `0.50`.

The YOLO NMS threshold is a different setting and controls prediction suppression before matching.

## Important Evaluation Limitations

The paired evaluator calculates diagnostic precision, recall and F1 from eligible source/transformed pairs.

It does not calculate:

- mAP50.
- mAP50-95.

These metrics must be obtained through a separate benchmark process.

If a metric cannot be calculated, it should be represented as unavailable, not zero.

### Annotation limitation

Transformed images inherit source annotations. A transformation may change visibility, appearance or object location, so inherited labels may not accurately describe the transformed image.

Consequently, paired metrics and candidate failures should be treated as diagnostic evidence requiring visual review.

---

# 11. Adaptive Decision-Making

The adaptive policy uses the campaign objective, paired metrics, failure patterns, condition coverage, iteration history, seed and severity.

For `improve_robustness`, the policy uses available positive degradation components:

| Metric component | Weight |
|---|---:|
| Recall degradation | 0.35 |
| Precision degradation | 0.20 |
| F1 degradation | 0.35 |
| Increased false positives per ground-truth object | 0.10 |

The score is renormalized over available metrics and remains within `[0, 1]`.

It is a policy ranking score, not a benchmark metric.

For `discover_failures`, the policy prioritizes unseen failure categories and under-tested conditions.

The decision record includes:

- Objective.
- Previous metrics.
- Previous failure patterns.
- Candidate transformations.
- Candidate evidence.
- Selected transformation.
- Severity.
- Explanation.
- Evidence sufficiency.
- Strategy.
- Seed.
- Tie-break information.
- Timestamp.

The policy avoids repeating conditions while untested supported conditions remain, unless evidence justifies targeted retesting after coverage.

---

# 12. Campaign Artifacts and Reports

Campaign artifacts are stored under:

```text
artifacts/
└── dashboard_campaigns/
    └── <campaign_id>/
        ├── final_report.json
        └── metadata/
            ├── orchestration_config.json
            ├── campaign_history.json
            ├── dashboard_status.json
            ├── events.jsonl
            └── dashboard_campaign.json
```

Generated scenario images are referenced by campaign records and stored with campaign artifacts.

## Final Report

The `final_report.json` contains campaign-level information such as:

- `campaign_id`
- `domain`
- `objective`
- `status`
- `iterations_requested`
- `iterations_completed`
- `history`
- `errors`
- `warnings`
- `dataset_info`
- `checkpoint_path`
- `initial_transformations`
- `adaptive_decisions`
- `final_regression`
- `artifact_dir`
- `completed_at`

Nested records may be absent or incomplete for failed, interrupted or partially completed campaigns.

The complete event stream is stored separately in:

```text
metadata/events.jsonl
```

The normalized dashboard snapshot is stored in:

```text
metadata/dashboard_campaign.json
```

Copying only the JSON report does not copy the generated images referenced by its paths.

---

# 13. Local Campaign API

The dashboard backend exposes a versioned local API.

Default base URL:

```text
http://127.0.0.1:8765
```

| Method and route | Purpose |
|---|---|
| `GET /api/v1/health` | Checks API readiness and supported domain. |
| `POST /api/v1/campaigns/validate` | Validates campaign configuration and resources. |
| `POST /api/v1/campaigns` | Creates and starts a background campaign. |
| `GET /api/v1/campaigns` | Lists persisted campaigns. |
| `GET /api/v1/campaigns/{id}` | Retrieves campaign status, configuration, history, decisions, events and report. |
| `GET /api/v1/campaigns/{id}/events?after=N` | Retrieves ordered events after a sequence number. |
| `POST /api/v1/campaigns/{id}/resume` | Resumes an eligible interrupted campaign. |

The API enforces the supported driving domain, repository dataset/checkpoint defaults, validation split, CPU inference and artifact root.

Unsupported domains or transformations, invalid values, missing resources, duplicate IDs and concurrent runs return explicit errors.

---

# 14. Implementation and Validation Evidence

## Actual Dashboard Campaigns

Two actual campaigns were launched from the running dashboard using the production graph, driving adapter, procedural generator and YOLO inference.

| Campaign | Objective | Iterations | Scenarios | Source detections | Transformed detections | Adaptive decisions |
|---|---|---:|---:|---:|---:|---:|
| `dashboard-iddaw-20261110-1736` | `improve_robustness` | 10/10 | 11 | 61 | 55 | 9 |
| `dashboard-live-loop-20261110-1800` | `improve_robustness` | 2/2 | 3 | 35 | 30 | 1 |

Both campaigns used:

- IDD-AW validation split.
- Configured YOLO checkpoint.
- CPU inference.
- Seed `42`.
- One requested image per iteration.
- Initial `fog` and `rain`.
- Severity `0.5`.

The 10-iteration campaign completed with zero campaign errors or warnings.

It recorded 356 ordered events, including 112 actual stage starts and 112 matching completions.

The two-iteration campaign completed with zero campaign errors and recorded 76 events.

The dashboard was observed during a live validation stage, and the completed campaign was reopened after a browser refresh.

### Interpretation of these experiments

These runs demonstrate that the real IDD-AW campaign workflow executed successfully on the recorded samples.

The paired evaluation status was diagnostic-only.

The runs did not establish model improvement because:

- The paired matcher does not calculate mAP.
- The campaigns used small samples.
- Transformed labels were inherited and require visual review.
- VLM adjudication was skipped or unavailable.
- Hard-case persistence was skipped or unavailable.
- Regression comparison was unavailable without compatible benchmark reports.

The runs did not create VLM-confirmed or human-approved training cases.

## Automated Tests

The recorded full test-suite result after dashboard integration was:

```text
246 passed, 8 skipped
```

The dashboard/API tests used a deterministic test-only adapter and temporary data for fast contract and service testing. They are not represented as real IDD-AW inference.

The recorded validation also included:

```powershell
python -m compileall -q src/dashboard src/agent/dashboard_contract.py src/agent/orchestration.py
git diff --check
```

Both checks passed at the time of the recorded validation. Re-run them after subsequent code changes.

---

# 15. Current Limitations

1. The current end-to-end demonstrated domain is autonomous driving with IDD-AW. PCB is out of scope for the current project focus.
2. The dashboard service is a local single-backend-process implementation, not a multi-user deployment.
3. Dataset configuration, validation split, checkpoint and CPU device are fixed in the dashboard MVP.
4. Transformed images inherit source labels and require visual review.
5. Paired metrics are diagnostic matcher outputs, not benchmark mAP.
6. Candidate failures are not automatically verified.
7. VLM adjudication and hard-case storage are optional and were skipped or disabled in the recorded dashboard campaigns.
8. Candidate display does not imply human approval or automatic retraining.
9. Regression evaluation requires compatible baseline and candidate benchmark reports.
10. Pause and cancel controls are unavailable.
11. The Perception Lab uses a separate single-image transformation helper; campaign runs use `CoreGenerator`.
12. The Benchmark panel reads existing CSV data and does not automatically generate new benchmark results.
13. Campaign completion does not prove general robustness or model improvement.

---

# 16. Future Work

The following are proposed improvements, not capabilities claimed to be fully implemented.

## Experimental Validation

- Verify annotations for transformed images.
- Run larger campaigns with sufficient samples per condition and severity.
- Establish a leakage-safe held-out evaluation protocol.
- Run separate benchmark evaluation for mAP50 and mAP50-95.
- Compare compatible baseline and candidate benchmark reports.
- Repeat experiments across multiple seeds and report variability.

## Failure Review and Curation

- Add a human review and approval workflow for candidate failures.
- Enable and validate optional VLM adjudication with explicit operator consent and documented data handling.
- Connect approved cases to the existing curation and export workflow.
- Keep candidate, VLM-reviewed and human-approved statuses distinct.

## Model Improvement

- Introduce controlled retraining using approved hard cases as a separate workflow.
- Evaluate retrained checkpoints on held-out data.
- Add regression checks before accepting candidate models.
- Track model and checkpoint provenance across experiments.

## Dashboard Improvements

- Improve source/transformed detection visualizations.
- Add cross-campaign comparison.
- Improve report portability and artifact packaging.
- Provide searchable advanced event inspection.
- Improve stage-specific troubleshooting.
- Make diagnostic metrics and benchmark metrics easier to distinguish.

## Deployment and Extensibility

- Add multi-user service management if deployment requires it.
- Add additional domain adapters only when their datasets, generators, detector contracts and evaluation workflows are implemented and tested end-to-end.

---

# 17. Project Structure

Key project paths:

```text
Perceptron/
├── configs/
│   └── domain2_idd.yaml
├── docs/
├── iddaw_yolov8m_baseline/
│   └── weights/
│       └── best.pt
├── src/
│   ├── agent/
│   │   ├── adapters/
│   │   │   └── driving.py
│   │   ├── adaptive_policy.py
│   │   ├── dashboard_contract.py
│   │   ├── orchestration.py
│   │   └── orchestration_state.py
│   ├── dashboard/
│   │   ├── app.py
│   │   └── campaign_service.py
│   └── generation/
│       └── core_generator.py
├── artifacts/
│   └── dashboard_campaigns/
├── tests/
├── requirements.txt
└── README.md
```

This is a map of key components, not an exhaustive repository listing.

---

# 18. Troubleshooting

| Problem | Suggested action |
|---|---|
| Campaign API disconnected | Start the backend service and refresh Streamlit. |
| Configuration validation fails | Check the dataset YAML, validation split, image/label paths, checkpoint and supported options. |
| Dataset not found | Verify the local IDD-AW dataset paths. |
| Checkpoint missing | Restore the configured checkpoint at its expected project location. |
| Unsupported transformation | Use only `fog`, `rain`, `glare`, `low_light` or `occlusion`. |
| Campaign fails | Reopen it from history and inspect errors, warnings and failed stages. |
| Campaign appears stuck | Check the backend terminal and allow time for CPU inference. |
| No paired metrics | Check valid labels and source/transformed predictions. Missing data is unavailable, not zero. |
| Candidate failure looks incorrect | Compare the images and visually review inherited annotations. |
| Missing generated image | Check the artifact path referenced by the scenario record. |
| Campaign history unavailable | Verify API connectivity and persisted campaign metadata. |
| Benchmark panel is empty | Check whether the existing benchmark CSV is present. |
| Perception Lab has no images | Verify the configured validation image directory. |

---

# 19. Glossary

| Term | Meaning |
|---|---|
| Adapter | Domain-specific component connecting the shared graph to application-specific functionality. |
| Adverse condition | A challenging environmental condition such as fog or rain. |
| Adaptive policy | Rules that select subsequent tests using recorded evidence and condition coverage. |
| Campaign | One configured multi-iteration testing experiment. |
| Checkpoint | Saved model weights used for inference. |
| Detector | The YOLO object detection model. |
| Event | Persisted record of a campaign or graph-stage transition. |
| Ground truth | Annotation representing the expected object class and location. |
| Hard case | Candidate example selected for possible review or curation. |
| IoU | Intersection over Union, a bounding-box overlap measurement. |
| Iteration | One round of scenario generation, inference and evaluation. |
| LangGraph | Framework used to orchestrate graph nodes and conditional routes. |
| mAP | Mean Average Precision, a benchmark object detection metric. |
| NMS | Non-maximum suppression applied to overlapping predictions. |
| Paired evaluation | Comparison of original and transformed predictions against available labels. |
| Severity | Intensity of an environmental transformation. |
| VLM | Vision-language model that may be configured to review candidate examples. |

---

# 20. Demonstration Outline

For a short project demonstration:

1. Introduce Perceptron and explain the problem of adverse-condition perception testing.
2. Explain the shared graph, driving adapter, generator, detector and adaptive policy.
3. Open the dashboard and confirm the Campaign API connected status.
4. Configure a campaign using two iterations, one image per iteration, fog and rain, severity `0.5` and seed `42`.
5. Validate the configuration.
6. Start the campaign and show the campaign ID.
7. Explain the actual event-driven workflow stages.
8. Compare source and transformed precision, recall and F1.
9. Explain the adaptive decision and why the next condition was selected.
10. Inspect a candidate failure and explain the inherited-annotation limitation.
11. Open campaign history and download the final report.
12. Briefly demonstrate the separate Benchmark and Perception Lab sections.

### Suggested presentation explanation

"Perceptron is an adaptive perception stress-testing framework developed for autonomous-driving object detection.

It generates adverse-condition scenarios and evaluates the detector on original and transformed images.

The system analyses the resulting predictions using available annotations and calculates paired diagnostic metrics such as precision, recall and F1.

Based on recorded evidence, the adaptive policy selects a supported condition for the next testing iteration.

This creates a feedback-driven testing workflow in which subsequent experiments are guided by observations from previous tests.

The dashboard allows us to configure campaigns, monitor the workflow, inspect detection behaviour, understand adaptive decisions and review persisted reports.

The objective is to identify potentially challenging conditions and guide further investigation of perception-system weaknesses."

---

# 21. Conclusion

Perceptron integrates procedural adverse-condition generation, YOLO object detection, detection matching, paired diagnostic evaluation and adaptive testing decisions into a shared orchestration workflow.

Its primary contribution is a systematic and inspectable approach to testing autonomous-driving perception under challenging visual conditions.

The framework records what was tested, what the detector predicted, which diagnostic evidence was available and how the adaptive policy selected subsequent conditions.

Perceptron should currently be understood as an **adaptive perception stress-testing and diagnostic framework**. Demonstrating actual robustness improvement requires verified annotations, larger controlled experiments, independent benchmark evaluation and appropriate held-out testing.
