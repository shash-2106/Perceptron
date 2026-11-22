# Dashboard Guide — the Perceptron website

How to start and use the Perceptron website: closed-loop learning for IDD-AW driving and DeepPCB inspection (code in `src/closed_loop/`). Section A13 explains how anyone can set it up and run it from a fresh clone of the repository.

## A1. Start it

From the repository root, in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.closed_loop serve
```

Open **http://127.0.0.1:8600**. Keep the terminal open, and press **Ctrl+C** to stop.

It runs on the CPU and needs no GPU and no API key. It needs:

| Resource | Path |
|---|---|
| IDD-AW images and labels | `data/processed/idd_aw/images/{train,val}`, `labels/...` |
| IDD-AW detector | `iddaw_yolov8m_baseline/weights/best.pt` |
| DeepPCB (converted) | `data/processed/pcb/...` (create it with `python -m src.closed_loop prepare-pcb` from `data/raw/pcb/DeepPCB_public`) |
| PCB detector | `experiments/domain1_pcb/best.pt` |

Long work (the closed-loop agent and retraining) runs in a separate background process.
The page never freezes, and you can close the browser and come back later. Everything is
stored in `artifacts/closed_loop/perceptron.db`, so the history is still there after a restart.

## A2. Layout

The top bar has four tabs: **Test Lab**, **Training History**, **Hard Cases** and **Simulator**.
On the right it shows the model each use case is currently using, plus a red pulse while an
agent is running or waiting for approval.

The **Test Lab** scrolls sideways through four chapters: **01 Choose → 02 Single pass →
03 Agent → 04 Improvement**. To move between them you can:

- scroll the mouse wheel when a chapter has nothing more to scroll,
- use the ← and → keys,
- click the pill at the bottom of the screen, or
- click the large "→" link at the end of each chapter.

On a phone the chapters stack vertically instead.

## A3. Test Lab — 01 Choose

- **Use case:** *Autonomous driving* (IDD-AW, YOLOv8m) or *PCB inspection* (DeepPCB, YOLOv8s).
- **Class:** shows only images that contain the class you pick, such as `person` or
  `Short`. That class is then highlighted in later views.
- **Image:** a dropdown plus a scrolling filmstrip. The dashed boxes on the large preview
  are the **human annotations** (ground truth).
- **Image pools.** Each domain's validation split is divided once, in a fixed way:
  - **IDD-AW:** 285 pickable images and 190 held-out images.
  - **PCB:** 300 pickable and 200 held-out.
  - Held-out images are **never shown and never trained on**. They are kept for the
    before/after measurement.
- **PCB caveat** (shown on the page). The PCB checkpoint was trained on a different PCB
  dataset, not DeepPCB, so on DeepPCB it detects almost nothing. Its "before" numbers are
  real but reflect that mismatch. DeepPCB's *pin-hole* class is mapped to the
  checkpoint's *Missing-hole*.

## A4. Test Lab — 02 Single-pass prediction (before learning)

1. **Model** defaults to `<domain>-base`, the original model. Later models appear here
   after closed-loop runs, so you can compare them on the same image.
2. **Observation condition** and **severity**, both applied by the project's procedural
   generator:
   - **IDD-AW:** fog, rain, night glare, low light, and wiper occlusion (test only).
   - **PCB:** uneven lighting, specular reflections, defocus blur, and dust (test only).
   - "Test only" conditions can hide objects, so they are never used for training.
3. **Seed** (to reproduce an exact render) and **confidence ≥** (the detector threshold).
4. **Run prediction.** The page shows:
   - the original image and the stressed image,
   - the model's boxes (yellow, with confidence) and the ground truth (blue = predicted
     correctly, dashed red = failed),
   - the counts: correct, missed or wrong, and false positives,
   - precision, recall and F1, and a status for every annotated object.

**Correct** means a prediction matches an annotated object with IoU ≥ 0.5 and the right class.

## A5. Test Lab — 03 Closed-loop perception agent

Click **Run closed-loop agent**. The image you chose goes through a real LangGraph with 16
nodes. The diagram is drawn from the compiled graph, and a node lights up only when the
backend records that node's start or finish event:

- grey = not reached yet
- red pulse = running
- white = done
- amber = waiting for you
- dark red = failed

An edge lights up when execution actually passes along it.

| # | Node | What it really does |
|---|---|---|
| 01 | Load image & model | Reads the image, its annotations and the current model (with its SHA-256) |
| 02 | Initial inference | Runs the detector on the original image |
| 03 | Failure identification | Checks each object for correct / missed / wrong class / poorly localised |
| 04 | Observation analysis | Applies every trainable condition at severities 0.35, 0.65 and 0.95 and measures recall (shown as a heat map with thumbnails) |
| 05 | Adaptive stress selection | Ranks conditions by measured recall drop (*exploit*); if nothing degrades, it *explores* the top one. Chooses a severity band starting where failures begin |
| 06 | Hard-case generation | Renders the chosen conditions on **your image** (several severities and seeds) and on related **training** images that contain the same classes. Every transform keeps pixels aligned, so the labels stay valid |
| 07 | Evaluate generated images | Runs the detector on every generated image |
| 08 | Failure verification | Keeps a case only if (a) it re-renders with an identical SHA-256, (b) the model fails on at least one object whose label the generator does not flag as possibly invisible, and (c) its source is not a held-out image |
| 09 | Hard-case storage | Saves the verified cases to SQLite with full provenance (source, condition, severity, seed, SHA-256) |
| 10 | Held-out baseline | Freezes the evaluation set **before any training**: held-out images, clean and under the chosen conditions. Scores the current model on it |
| 11 | Human approval | The run **stops** until you approve. You can untick any case you don't trust. Nothing is trained without approval |
| 12 | Dataset preparation | Approved cases plus an equal number of clean training images ("replay"). A leakage check confirms no training source is a held-out image |
| 13 | Controlled retraining | Fine-tunes the current model (Ultralytics, CPU). The real loss for each epoch appears live |
| 14 | Regression evaluation | Scores the new model on **exactly the same** held-out items, compares them object by object, and applies the gate |
| 15 | Model registration | **PASS** makes the new model current. **FAIL / INVALID** rejects it and keeps the old one |
| 16 | Report | Saves the summary (`artifacts/closed_loop/runs/<run>/report.json`) |

- **Inspector (left).** It follows the node that is running. Click any finished node to see
  what it produced: probe heat map, chosen conditions and why, generated images,
  failure examples, verification counts, epoch losses, and so on.
- **Execution log (right).** These are the backend's own messages, newest first.
- **Approval.** When node 11 turns amber, the batch appears in the inspector:
  1. Untick any cases you want to exclude.
  2. Enter your reviewer name.
  3. Click **Approve batch and retrain** or **Reject batch**.
- **Timing on this CPU.** Up to the approval gate takes about 3–5 minutes for IDD-AW.
  Retraining plus re-evaluation takes about 30–90 minutes (measured: about 80 minutes for 106 training images × 10 epochs), depending on how many cases
  are approved.
- **Limits.** Only one run can be in progress at a time, and only one run per use case can
  wait for approval.
- **Earlier runs.** If you open the page later, the agent view replays the latest run's
  recorded events from the database.

## A6. Test Lab — 04 Improvement (the main result)

This chapter is computed from the latest finished run that retrained a model. It shows:

- **BEFORE → AFTER:** recall on the held-out images under the chosen conditions, for the
  original model and for the retrained model. Both are scored on the same images.
- **Previously failed cases recovered (%)** = recovered ÷ previously failed × 100, where:
  - a *case* is one annotated object in one held-out image,
  - *previously failed* means the original model didn't predict it correctly,
  - *recovered* means the updated model now does.
- **Recovered / still failing / newly broken.** "Newly broken" counts cases that were
  correct before and are wrong now. It is always shown.
- **Held-out performance:** recall, precision and F1 before and after, under stress and on
  **clean images**. The clean figures are the regression check.
- **Regression checks.** **PASS** requires all four:
  - stressed F1 improves by at least 0.01 (a tie or a tiny wobble is not an improvement),
  - recovered > newly broken,
  - clean recall drops by ≤ 0.02,
  - clean precision drops by ≤ 0.03.

  **INVALID** means the comparison can't be trusted, for example because the original
  model made no errors.
- **Breakdowns:** recovery by class and by observation condition.

**Why the comparison is fair:** the held-out set is fixed and scored before training. It
comes from a pool that is never trained on, the leakage check runs on every run, and the
"after" score uses the identical items.

## A7. Training History

- **Capability across runs** (one strip per use case): each run's recovered %, held-out
  recall before → after, gate verdict, and the model change (for example
  `idd-base → idd-<run>`). Successive runs start from whichever model is current, so this
  strip shows capability across runs.
- **All runs:** click a row to see:
  - the image, conditions and severity band, and whether the agent exploited or explored
  - how many cases were generated, failing and verified, and how many approved (and by whom)
  - training set size (hard cases + replay) and the leakage check
  - models before → after, the full before/after table and the gate reasons
  - the loss for each epoch and the training log
  - **Open in Test Lab**, which replays the run on the diagram

## A8. Hard Cases

- **Archive:** every verified hard case. Six representative cases come first, picked
  across conditions and failure types. **Browse all** shows the rest.
- **Filters:** use case, failure type, observation condition, severity (low < 0.4 ≤ medium
  < 0.7 ≤ high), campaign (run), and approval status.
- **Identifiers:** case IDs, file names and hashes are hidden until you tick
  **Show identifiers**.
- **Detail view (click a card):**
  - the original image with ground truth
  - the stressed image with the previous model's prediction
  - the updated model's prediction, when that case was approved and a model was retrained
  - a status for each object, before and after

  The updated prediction is labelled *"this image was in the training set"*. It shows
  learning on that case, **not** generalisation. Generalisation is what chapter 04
  measures.

## A9. Simulator

This tab is the original simulator-based research track (physical state vs observation).
It shows the finished experiment's numbers read from
`artifacts/physical_state/reports/experiments/<id>/results.json`, plus the simulator
contact sheets. **Launch the full simulator dashboard** starts the existing Streamlit app on
port 8501.

## A10. Demo script (about 15 minutes, plus waiting time)

**Before the demo,** finish one complete run per use case, so the Improvement and
Training History pages already have results. Retraining takes 30–90 minutes on this CPU,
so a fresh run can't finish while your guide watches.

1. **Choose** (1 min). Pick *Autonomous driving*, filter by `person`, and pick an image.
   Point out the dashed ground-truth boxes and the note that held-out images are never shown.
2. **Single pass** (2 min). Keep the base model and run the clean image, then fog at 0.9.
   Show the boxes, the per-object statuses and the drop in recall. *This is the model
   before learning.*
3. **Agent** (5 min). Click **Run closed-loop agent**. While it runs, explain that each
   node lights up only from a real LangGraph event. Click:
   - *Observation analysis* to show the heat map,
   - *Adaptive stress selection* to show why it chose the conditions it did,
   - *Hard-case generation* to show variants of your image plus related images,
   - *Failure verification* to show the SHA-256 and label checks.

   When **Human approval** turns amber, open the batch and untick one case to show that
   the human is in control. Then either:
   - approve it and come back later, or
   - continue with the run you prepared before the demo (**Training History → Open in
     Test Lab**).
4. **Improvement** (3 min). Show BEFORE → AFTER, then the recovered % and what it means.
   Point out:
   - the "newly broken" count,
   - the clean regression check and the gate verdict,
   - the breakdowns by class and by condition.
5. **Training History** (2 min). Show capability across runs and expand one run to show
   its log and epochs.
6. **Hard Cases** (1 min). Filter by condition and open a case to compare before and after.
7. **Simulator** (optional, 1 min). The physical-state research track and its experiment.

If the gate says **FAIL**, that is a legitimate result: Perceptron refused to replace the
model because a check failed, and the checks table shows which one.

## A11. Limitations (say these if asked)

- **Small held-out sets.** Each run uses 48 IDD-AW or 60 DeepPCB held-out images (clean
  plus each chosen condition), and each run's improvement comes from a single fine-tune
  (seed 0). Treat small differences as noise; repeated runs give a better picture.
- **Synthetic conditions.** Fog, glare and the rest are procedural 2-D effects. They are
  pixel-aligned, so labels stay valid, but they are not physically exact.
- **The generator's label-ambiguity check is a heuristic.** Cases whose failures are all on
  flagged objects are excluded.
- **PCB uses a mismatched checkpoint** (see A3). A DeepPCB-trained baseline would make the
  PCB numbers meaningful as a robustness measure.
- **No GPU.** Retraining is CPU-only, so a full run (10 epochs) takes about 30–90 minutes.

## A12. Troubleshooting

| What you see | What to do |
|---|---|
| Page says it cannot reach the server | Start `python -m src.closed_loop serve` and reload |
| "Another closed-loop run is in progress" | Wait for it, or open it in the agent chapter |
| "A … run is waiting for approval" | Approve or reject it in chapter 03 (or open it from Training History) |
| Run shows *failed — worker process exited unexpectedly* | The background process died (for example, the PC slept or restarted). Start a new run; the log is in `artifacts/closed_loop/runs/<run>/log.txt` |
| PCB shows 0 detections | Expected with the current PCB checkpoint (see A3) |
| Improvement chapter is empty | No run has retrained a model yet for that use case |

---

## A13. Running the website (fresh clone)

The code is on GitHub, but the **datasets, the IDD-AW model weights and your results are
not**. `.gitignore` excludes `data/`, `*.pt` files and `artifacts/`, because they are too
large or personal for git. Without them the website still opens, but each use case shows
as unavailable, with the reason.

### What is in the repository, and what must be added

| Item | In the repo? | Where it must be |
|---|---|---|
| Code, website, configs, tests | Yes | — |
| PCB model | Yes | `experiments/domain1_pcb/best.pt` |
| IDD-AW model (≈50 MB) | **No** | `iddaw_yolov8m_baseline/weights/best.pt` |
| IDD-AW images and labels | **No** | `data/processed/idd_aw/images/{train,val}` and `data/processed/idd_aw/labels/{train,val}` |
| DeepPCB images and labels | **No** (public download) | `data/raw/pcb/DeepPCB_public` → converted into `data/processed/pcb` |
| Past runs, hard cases, retrained models | **No** | `artifacts/closed_loop/` (optional) |

### Step by step (Windows PowerShell)

You need Python 3.11 or newer (developed on 3.13) and Git. No GPU is needed.

1. **Get the code**
   ```powershell
   git clone <repository-url> Perceptron
   cd Perceptron
   ```
2. **Create a virtual environment and install the packages** (one time only)
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Add the IDD-AW model.** Get `best.pt` from the project team, for example from a shared
   drive, and put it in `iddaw_yolov8m_baseline\weights\best.pt`.
4. **Add the IDD-AW dataset.** Get the processed IDD-AW folder from the project team and
   place it so that these folders exist:
   `data\processed\idd_aw\images\train`, `images\val`, `labels\train` and `labels\val`.
   The image and label file names must match, for example `FOG_105_00000005.jpg` and
   `FOG_105_00000005.txt`. The validation split must match the original exactly (475
   images); otherwise the held-out pool will differ.
5. **Download and convert DeepPCB** (public; about 1,500 image pairs)
   ```powershell
   git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data\raw\pcb\DeepPCB_public
   .\.venv\Scripts\python.exe -m src.closed_loop prepare-pcb
   ```
   This creates `data\processed\pcb`: 1,000 training images and 500 held-out images,
   using DeepPCB's official split.
6. **(Optional) Check the setup**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/closed_loop -q
   ```
   All tests should pass. The last test runs a tiny real closed loop and takes under a
   minute.
7. **Start the website**
   ```powershell
   .\.venv\Scripts\python.exe -m src.closed_loop serve
   ```
   Open **http://127.0.0.1:8600**. Both use cases should now be selectable. To let other
   devices on the same network open it, use `serve --host 0.0.0.0` and open
   `http://<this-computer's-IP>:8600`. Only do this on a trusted network: the site has no
   login.

On macOS or Linux, use `python3 -m venv .venv` and `.venv/bin/python` in place of
`.\.venv\Scripts\python.exe`.

### Bringing your existing results along (optional)

A fresh clone starts with an empty Training History and Hard Cases archive. To show
existing runs on another computer:

1. Copy the whole `artifacts\closed_loop\` folder from the original computer. It holds the
   database, generated images and retrained models.
2. Put it in the same place in the new copy.
3. Make sure both computers have the **same datasets and model files**. The database
   records each model's SHA-256, and a checkpoint that differs is refused.

### If something does not work

| Symptom | Cause / fix |
|---|---|
| Use case greyed out, "checkpoint missing" | Step 3 (IDD-AW) was skipped, or `experiments/domain1_pcb/best.pt` is missing from the clone |
| Use case greyed out, "dataset split missing" | Step 4 or 5 was skipped, or the folders are in the wrong place |
| `ModuleNotFoundError` | Packages not installed (step 2), or the command was run with a different Python than `.venv` |
| Port 8600 already in use | Start with `serve --port 8700` and open that port instead |
| Retraining is very slow | Expected on CPU: about 3 s per image per epoch; a full run (10 epochs) takes about 30–90 minutes |
| "does not match its registered SHA-256" | The model file differs from the one recorded in a copied `artifacts\closed_loop` database; use the same file or start with an empty `artifacts\closed_loop` |
