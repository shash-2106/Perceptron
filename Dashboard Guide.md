# Dashboard Guide

This guide explains how to launch the Perceptron dashboard, what each dashboard
section shows, and how to interpret its metrics and terminology. It describes
the current IDD-AW driving dashboard in `src/dashboard/app.py`.

> **Important:** Perceptron is a testing and diagnostic tool. A campaign changes
> which conditions are tested; it does not train the detector or prove that the
> detector has improved. Campaign metrics are calculated from a small sample and
> transformed images inherit labels from their original images, so candidate
> failures and metric changes need careful interpretation.

## 1. Launch the dashboard

The dashboard has two local processes: a campaign API and a Streamlit web app.
Run them in two separate PowerShell terminals from the repository root.

### Prerequisites

- Python dependencies from `requirements.txt`.
- The processed IDD-AW validation images and labels:
  - `data/processed/idd_aw/images/val`
  - `data/processed/idd_aw/labels/val`
- The campaign's configured dataset file: `configs/domain2_idd.yaml`.
- The campaign detector checkpoint:
  `iddaw_yolov8m_baseline/weights/best.pt`.

The single-image lab can fall back to a root-level `best.pt` if the configured
checkpoint is absent, but Campaign Runner is locked to the checkpoint path
listed above. Campaign inference currently runs on CPU.

### Set up the environment (first launch only)

If this repository does not already have a virtual environment:

```powershell
py -m venv .venv
```

Install the requirements once:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Start the campaign API

In the first PowerShell terminal, with its working directory set to the
repository root:

```powershell
.\.venv\Scripts\python.exe -m src.dashboard.campaign_service
```

The local API listens on `http://127.0.0.1:8765` by default. Keep this terminal
running while using Campaign Runner.

### Start Streamlit

In a second PowerShell terminal, also from the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in a browser. Stop either
process with **Ctrl+C** in its terminal.

The campaign API is bound to the local machine by default; it is not intended
to be exposed as a public service. If the page says the campaign backend is
unavailable, check that the API terminal is still running and that port `8765`
is not already occupied.

## 2. Dashboard layout and headings

### PERCEPTRON — Closed-Loop Agentic Perception Stress-Testing

The page introduction summarizes the loop: test a source image and its
transformed version, compare detector results with available labels, and use
recorded evidence to choose a condition to test next. It is an overview, not a
claim that the entire dataset has been evaluated.

### Sidebar — Legacy Benchmark / Lab View

These controls apply only to the older benchmark, Perception Lab, and legacy
gallery sections lower on the page. They do **not** configure Campaign Runner.

- **Testing Objective** switches between the benchmark/lab view and the legacy
  failure-visualization gallery. It is separate from the Campaign objective in
  the campaign form.
- **YOLO Confidence Threshold** filters predictions in the single-image
  Perception Lab. Campaign Runner has its own confidence setting.
- **Active Perception Pipeline** identifies the interactive lab's detector,
  checkpoint filename, and CPU inference device.

### Campaign Runner · Live Shared-Graph Execution

Campaign Runner runs a saved, multi-iteration campaign through the shared
workflow. It is the dashboard section to use when you want persisted campaign
history, live workflow stages, paired diagnostics, and a final report.

#### Configure an IDD-AW driving campaign

- **Campaign objective**
  - **Improve robustness** prioritizes supported conditions with measured
    degradation in paired diagnostics.
  - **Discover failures** prioritizes new or recurring candidate failure
    patterns.
- **Maximum iterations** sets the upper limit on test/evaluate/adapt rounds.
- **Images per iteration** sets how many validation images are sampled for each
  requested condition.
- **Initial transformations** chooses the supported conditions to try first.
  Later conditions are selected by the adaptive policy. Choose at least one.
- **Initial severity** sets the starting intensity of a generated condition.
  The supported range is `0.1` to `1.0`; later iterations may use an adjusted
  severity.
- **Random seed** controls deterministic choices where the workflow uses
  randomness. It does not guarantee bit-for-bit identical results across
  environments.
- **YOLO confidence threshold** removes predictions below this confidence
  before matching. A higher threshold generally produces fewer predictions.
- **YOLO overlap / NMS threshold** controls suppression of overlapping YOLO
  predictions. It is not the same as the fixed overlap criterion used by the
  paired diagnostic matcher.
- **Campaign ID** names the saved run. Use a distinct ID for a new campaign.
- **Dataset configuration** and **Detector checkpoint** are fixed by this
  dashboard version.
- **Validate configuration** checks the settings and local dataset/checkpoint
  prerequisites without starting a campaign.
- **Start campaign** starts the workflow in the local backend.

Campaign artifacts are saved under
`artifacts/dashboard_campaigns/<campaign_id>/`.

#### Live campaign status and workflow stages

The campaign header identifies the campaign and its status. The summary shows
the objective, current iteration, dataset split, and checkpoint. The progress
bar indicates how many iterations have completed or are in progress.

The stage display reflects persisted backend events, not an animation. Stages
include campaign initialization, dataset/configuration validation, model
loading, scenario generation, inference, failure analysis, paired evaluation,
adaptive decision-making, and report finalization. Optional stages such as VLM
review and hard-case storage may be skipped when they are not configured.

Stage indicators mean:

- **Running**: this stage is active.
- **Completed**: the stage finished.
- **Pending**: the stage has not run yet.
- **Skipped**: the workflow deliberately did not run an optional stage.
- **Not applicable**: the route or campaign state did not require that stage.
- **Failed**: the stage ended with an error.

Campaign statuses such as **running**, **completed**, **completed with errors**,
**interrupted**, or **failed** describe the workflow run, not the detector's
quality. A completed campaign can still have limited evidence or warnings.

#### Campaign history

Use **Open persisted campaign** and **Open selected campaign** to revisit a
saved run. If a backend stops while a run is active, completed iteration history
is retained and the dashboard may offer **Resume interrupted campaign**.
Resuming requires the same campaign ID and the original saved configuration.
Pause and cancel are not available.

#### Campaign outcome and evidence

This summary reports:

- **Campaign status**: the workflow's current or final state.
- **Completed iterations**: completed rounds compared with the requested
  maximum.
- **Adaptive decisions**: the number of recorded choices about what to test.
- **Candidate failures**: samples flagged by the matcher; these are not
  independently verified failures.
- **Conditions observed in saved scenarios**: transformations present in the
  campaign's recorded scenarios.

#### Paired source vs transformed evaluation

This section compares YOLO's predictions on the same labeled examples before
and after a transformation. For the latest evaluated iteration it displays
**Precision**, **Recall**, and **F1** for transformed images, with the source
value and the difference shown alongside. The iteration table and per-class
detail are available in **Iteration-by-iteration metrics and per-class
detail**.

**Valid pairs** counts labeled source/transformed examples that could be
evaluated. More pairs provide more evidence, but a small sample is still not a
formal benchmark.

The per-image matcher does not calculate **mAP50** or **mAP50-95**. Those
metrics being unavailable in this section means “not calculated,” not zero.
This section's values are diagnostics on campaign samples, not the saved stress
benchmark values below.

#### Adaptive testing decisions

This section shows the latest selected condition, the target iteration,
severity, reason, and evidence. It also labels the policy strategy:

- **Exploration** tests a supported condition that has not been tried.
- **Exploitation** prioritizes a condition with recorded degradation or failure
  evidence.

**Evidence sufficiency** may be **insufficient**, **limited**, or **sufficient**.
Insufficient or limited evidence is a cue to treat the choice as a testing
priority rather than a confident conclusion. The rule-based policy changes the
testing sequence; it does not change model weights.

#### Candidate failures and annotation review

This section presents source/transformed images, detection counts, annotation
status, and matcher findings for candidate analyses. Expand an item to inspect
the image pair; use **Advanced: labels, detections, and matcher output** for
the recorded data.

Transformed images inherit the source image's labels. A transformation can hide
or alter an object without changing those labels, so a flagged miss can be an
annotation mismatch rather than a true detector failure. Review the images and
annotations before treating any candidate as confirmed.

VLM adjudication and hard-case storage are optional workflow stages. A
candidate record or stored hard case is not automatically VLM-confirmed,
human-approved, or ready for training.

#### Warnings, report, and advanced records

- **Campaign warnings and errors** shows warnings and errors recorded by the
  backend or final report.
- **Download final campaign report** downloads the saved report as JSON when
  available.
- **Advanced: configuration, iteration history, and full report** exposes the
  persisted run details.
- **Advanced: recent backend events and node identifiers** shows recent
  timestamped workflow events and stage identifiers.

### Adverse Condition Stress Benchmark

This section reads the existing
`outputs/stress_benchmark/driving/stress_benchmark_summary.csv`. It is a
precomputed benchmark, not a live view of the currently selected campaign.
If the CSV is missing, the section reports that it could not be found.

- **Baseline Clean mAP50**: the clean-condition mAP50 from the baseline row.
- **Worst mAP Drop**: the condition/severity row with the largest mAP50 loss
  relative to the clean baseline.
- **Worst Recall Drop**: the condition/severity row with the largest recall
  loss relative to the clean baseline.
- **Peak Missed Objects**: the largest false-negative count in the table.
- **Performance Degradation Across Environmental Slices**: a bar chart of
  `Delta_mAP50` by condition and severity.
- **View Complete Benchmark Summary Table**: the raw rows and columns from the
  benchmark CSV.

In this benchmark, `Delta_mAP50` and `Delta_Recall` are changes relative to the
clean baseline. Negative values indicate a drop; the dashboard labels the
largest drop as the worst result. Always compare rows at the same metric and
check each row's condition and severity.

### Perception Lab: Single-Image Stress Test

The lab applies a local visual transformation to one validation image and runs
YOLO on the resulting image. It is not a campaign: it does not run multiple
iterations or calculate paired Precision/Recall/F1.

- **Select Validation Image** chooses the source image.
- **Single-image visual transformation** chooses the original image or a
  visual condition such as fog, rain, glare, low light, or occlusion.
- **Severity Level** controls the local transformation's intensity.
- **Run Stress Perception** runs inference and displays the clean source,
  transformed image, and rendered YOLO detections.
- **YOLO detections on shown condition** counts detections that remain after
  the confidence filter. A count alone does not establish whether detections
  are correct.
- **Source-label objects** shows labels from the original image. After a
  transformation these labels are unverified and may no longer fit what is
  visible.

Inspect the boxes and labels visually. The lab's local transformation
implementation is separate from Campaign Runner's scenario-generation
workflow.

### Legacy Failure-Visualization Gallery

This gallery browses existing PNG files from
`outputs/stress_benchmark/driving/failure_visualizations/`. Its file count,
filename hints, and preview are for browsing only: the gallery does not verify
failures, connect files to the current campaign, or export data.

- **Existing Failure-Visualization Files** lets you select and view a file.
- **File information** shows the filename and a condition hint, if the
  filename contains one.
- **Curation and retraining status** clarifies that this view does not approve
  labels, export a training dataset, or start retraining.

## 3. Metrics and terminology

### Detection and matching terms

| Term | Meaning in this dashboard |
|---|---|
| **Source / clean image** | The original IDD-AW validation image before a stress transformation. |
| **Transformed image / scenario** | A generated or locally altered version of a source image. |
| **Ground truth / source labels** | Human-provided annotations associated with the original image. They may not describe the transformed image accurately. |
| **Detection / prediction** | An object class and bounding box predicted by YOLO, with a confidence score. |
| **Bounding box** | The rectangle around an object. The lab's `x1`, `y1`, `x2`, `y2` columns are its corner coordinates in the image. |
| **Class** | The predicted or annotated category, such as car, person, bus, or truck. |
| **Confidence** | YOLO's score for a prediction. Predictions below the configured confidence threshold are filtered out before campaign matching or lab display. It is not a guarantee of correctness. |
| **IoU (Intersection over Union)** | The overlap between two boxes, calculated as intersection area divided by union area. The matcher uses box overlap and class agreement to decide whether a prediction matches an annotation. |
| **NMS (Non-Maximum Suppression)** | A YOLO post-processing step that removes sufficiently overlapping duplicate predictions. The form's overlap/NMS threshold controls this step; it is distinct from the matcher's fixed IoU criterion. |
| **True positive (TP)** | A prediction matched to a ground-truth object with the correct class. |
| **False positive (FP)** | A prediction that is not a correct match, including an unmatched or wrong-class prediction. |
| **False negative (FN)** | A ground-truth object that was not correctly detected. This is a missed object. |
| **Candidate failure** | A matcher-flagged issue such as a miss, false detection, or box/class error. It is a prompt for review, not a confirmed real-world failure. |

### Metrics

For matched counts from the diagnostic matcher:

- **Precision** = `TP / (TP + FP)`. Of the predicted objects, the share that
  matched correctly. Lower precision often means more false detections.
- **Recall** = `TP / (TP + FN)`. Of the labeled objects, the share detected
  correctly. Lower recall often means more missed objects.
- **F1** = `2 × TP / (2 × TP + FP + FN)`. A combined measure that balances
  precision and recall.
- **Valid pairs** = the number of labeled source/transformed image pairs used
  for paired diagnostics.
- **Percentage-point change** = transformed metric minus source metric,
  multiplied by 100. For example, 80% to 75% is **−5 percentage points**.
  This is not a 5% relative change.
- **mAP50** = mean Average Precision at an IoU threshold of 0.50, a common
  object-detection benchmark metric.
- **mAP50-95** = mean Average Precision averaged over IoU thresholds from 0.50
  through 0.95. This stricter aggregate rewards more accurate box localization.

mAP metrics are available in the precomputed benchmark when its CSV provides
them; they are not calculated by Campaign Runner's per-image matcher. Do not
compare campaign Precision/Recall/F1 directly with benchmark mAP as if they
were the same measurement.

### Campaign and adaptive-policy terms

| Term | Meaning |
|---|---|
| **Campaign** | One saved run with a configuration, iteration history, events, and (if completed) a final report. |
| **Iteration** | One round of generating scenarios, running inference, evaluating evidence, and potentially selecting the next condition. |
| **Transformation / condition** | A supported visual stressor such as `fog`, `rain`, `glare`, `low_light`, or `occlusion`. |
| **Severity** | The configured intensity of a visual stressor, from `0.1` to `1.0`. It is not a probability or a model score. |
| **Adaptive policy** | A rule-based controller that selects a supported condition based on recorded test evidence and the campaign objective. |
| **Objective** | The campaign's prioritization rule: robustness prioritizes measured degradation; failure discovery prioritizes candidate failure patterns. |
| **Evidence sufficiency** | The policy's indication of how much usable evidence it has: insufficient, limited, or sufficient. |
| **Seed** | A value used to make supported random choices repeatable where possible; it cannot guarantee identical results in every environment. |
| **VLM adjudication** | Optional review of candidate examples by a vision-language model. It only occurs when configured and does not replace human annotation review. |
| **Hard case** | An example recorded for potential later review/curation. Stored does not mean approved for training. |
| **Regression gate** | An optional comparison against compatible benchmark reports. If compatible reports are unavailable, it may be skipped. |
| **Final report** | A JSON summary of the campaign outcome, configuration, completed work, warnings, and errors. |

## 4. How to interpret results responsibly

1. **Check the data source.** Campaign diagnostics, the saved benchmark CSV,
   the single-image lab, and the legacy image gallery are separate views with
   different inputs and purposes.
2. **Check sample size and labels.** Read the valid-pair count and annotation
   status. A few sampled images cannot establish performance across all
   conditions or the full dataset.
3. **Inspect transformed images.** Source labels are inherited after
   transformation, so review apparent misses and box mismatches in the image
   pair.
4. **Read metric direction correctly.** Higher precision, recall, and F1 are
   generally preferable; a negative source-to-transformed delta indicates a
   decrease. Interpret counts and percentages with their denominators.
5. **Treat adaptive choices as test priorities.** Exploration or exploitation
   describes why the policy picked the next test. It is not a training step or
   evidence that the detector improved.
6. **Review warnings and the final report.** A completed workflow can contain
   errors, skipped optional stages, or limited evidence.
7. **Do not use unreviewed candidates as ground truth.** Human verification
   and a separate approved data/retraining process are required before
   changing model weights.

## 5. Troubleshooting

| What you see | What to check |
|---|---|
| Campaign backend unavailable | Start `src.dashboard.campaign_service` in its own terminal. Confirm it is listening on `127.0.0.1:8765`. |
| Configuration validation fails | Confirm the IDD-AW config, validation images/labels, and fixed campaign checkpoint exist at the paths listed under prerequisites. |
| No validation images in Perception Lab | Check `data/processed/idd_aw/images/val` and the `path` in `configs/domain2_idd.yaml`. |
| Labels or paired metrics unavailable | Check that matching label text files exist under `data/processed/idd_aw/labels/val`; the matcher needs labeled pairs. |
| Benchmark section reports a missing CSV | The precomputed summary at `outputs/stress_benchmark/driving/stress_benchmark_summary.csv` is absent. This does not prevent Campaign Runner from producing campaign diagnostics. |
| Campaign is interrupted | Completed iteration history remains saved. Use the dashboard's resume action with the original campaign configuration, or inspect the campaign report and status files under `artifacts/dashboard_campaigns/`. |
| Dashboard opens but campaign actions fail | Keep both processes running and check their terminal output for dependency, path, port, or checkpoint errors. |
