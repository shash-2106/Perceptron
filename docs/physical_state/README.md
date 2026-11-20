# Perceptron — physical-state perception under changing observation conditions

This is the research system described in *Perception of Physical State Under Changing Observation
Conditions*. A closed-loop agent queries a simulator (world model) for hard combinations of
physical-state change and observation shift. It tests the current estimator, mines the estimator's
failures, and retrains under human approval and a regression gate.

The code lives in `src/physical_state/` and is independent of the YOLO detection track in
`src/agent`, `src/perception` and `src/storage`, which it neither imports nor modifies.

---

## 1. Install and verify

```powershell
# from the repository root, using the existing virtual environment
.\.venv\Scripts\python.exe -m pip install -r requirements.txt     # torch (CPU is enough), streamlit, langgraph …
.\.venv\Scripts\python.exe -m src.physical_state info             # validates all configs, creates the database
.\.venv\Scripts\python.exe -m pytest tests/physical_state -q       # unit + integration + dashboard tests
```

No GPU, paid API or external dataset is required.

## 2. Run it

### Dashboard (recommended)

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/physical_state/dashboard/app.py
```

Open http://localhost:8501. On a fresh checkout, go to **System setup** first: click
**Generate datasets** (about 3 minutes), then **Start training** (about 10 minutes on a laptop CPU).
Every long action runs as a background process; its live log appears on the page.

### Command line (same code paths)

| Purpose | Command |
|---|---|
| Generate the fixed dataset splits | `python -m src.physical_state generate-data` |
| Train a model (and promote it) | `python -m src.physical_state train --variant temporal --promote --evaluate` |
| Frame-only baseline | `python -m src.physical_state train --variant frame_only --evaluate` |
| Evaluate a version | `python -m src.physical_state evaluate --version <v>` |
| Start a campaign | `python -m src.physical_state campaign-start --environments surface --iterations 3 --scenarios 48 --rounds 1` |
| Approve a retraining batch | `python -m src.physical_state approve --run-id <campaign>-r1 --reviewer "<name>"` |
| Resume after approval or pause | `python -m src.physical_state campaign-resume --campaign-id <id>` |
| Pause / stop | `python -m src.physical_state campaign-control --campaign-id <id> --request pause` |
| Full experiment protocol | `python -m src.physical_state experiment --experiment-id exp1 --seeds 0 1 2` |
| Regenerate a report | `python -m src.physical_state report --campaign-id <id>` |
| Simulator contact sheets (figures for the report) | `python -m src.physical_state preview` → `artifacts/physical_state/reports/figures/` |

In Windows PowerShell, pass JSON configurations with `--config-file <path>` rather than
`--config-json`, because PowerShell 5.1 strips the inner quotes.

(`python` means `.\.venv\Scripts\python.exe`.) The `dev` profile is the default. Use `--profile final`
for larger splits; sizes are set in `configs/physical_state/settings.yaml`.

---

## 3. Architecture

```
Simulator (world model)  ──►  frames + healthy reference + operating context
  physical state ⊥ observation        │
                                      ▼
            CNN encoder (per frame, frame − reference) → GRU (temporal state) → heads:
            change? · defect type · severity · per-frame onset · coarse localisation
                                      │
            MC-dropout + temperature scaling → uncertainty gate → normal / changed / ambiguous
                                      │
 LangGraph agent: select cells (Thompson sampling) → render → infer → evaluate vs ground truth →
 analyse failures → mine + verify (re-render, SHA-256) → persist (SQLite) → update evidence → …
 → propose batch (leakage check, family split) → HUMAN APPROVAL (interrupt) → fine-tune (+ replay)
 → regression gate on val / val_hard (PASS / FAIL / INVALID) → register → next round → report
```

| Package | Responsibility |
|---|---|
| `core/` | Pydantic schemas (`PhysicalState`, `ObservationState`, `ScenarioSpec`, ground truth), config loading, seeds, logging |
| `simulation/` | `ScenarioAdapter` base class and the three environments, condition sampler, contact sheets |
| `perception/` | Encoder, temporal model, state estimator, MC dropout and calibration, inference, checkpoints |
| `training/` | Dataset rendering and caching, trainer, model registry, controlled retraining |
| `evaluation/` | Metrics, failure analyser, regression gate, evaluator, experiment protocol |
| `hard_cases/` | Mining with determinism verification, curation (leakage check, family split), human review |
| `agent/` | Campaign config, adaptive policy, LangGraph nodes and graph, runner (start / resume / pause / stop) |
| `storage/` | SQLite store, background job manager |
| `dashboard/` | Streamlit app (11 pages) |

### Key design decisions (why)

* **State and observation are separate generative stages.** The defect is drawn in object
  coordinates. Lighting, weather, optics and geometry are applied afterwards, and sensor noise
  comes last. Masks pass through the same geometric transforms, so labels are **regenerated,
  never inherited**.
* **Deliberate confounders.** Glints look like scratches, shadows and rain streaks look like cracks,
  and oil sheen looks like corrosion. Without them the problem would be trivially separable.
* **Observability-aware ground truth.** The simulator measures how much of a defect's signal
  survives each frame. An invisible defect's correct answer is *ambiguous* (escalate), not
  "normal". Damage persists, so a defect seen once and occluded later is still observable.
* **Selective prediction.** The escalation threshold minimises expected cost, with a wrong claim
  costing 1 and a human review costing `abstention_cost` (0.3).
* **Evidence-driven policy.** A Beta posterior per cell with an empirical-Bayes pooled prior: an
  untested cell inherits its condition's failure rate instead of "0 %". Thompson sampling then
  balances exploration and exploitation. Every decision is logged with its evidence and reason.
* **No test-set contamination.** The regression gate uses `val` and `val_hard`. The `test_*` splits
  are used only by evaluation and experiments.
* **Fair comparison.** The open-loop baseline gets exactly the same number of new samples per round
  and environment as the closed loop, and passes the same gate.

---

## 4. Experiment protocol (Experiments page or `experiment` command)

Every approach is evaluated on the same held-out splits:

| Split | Content |
|---|---|
| `test_clean` | nominal observation |
| `test_hard` | 1–2 conditions at severity 0.35–1.0 |
| `test_heldout_combo` | condition pairs the agent is never allowed to query |

| Approach | Meaning |
|---|---|
| `frame_only` | frame-level anomaly-detection baseline |
| `temporal` | temporal + context + reference model, no loop |
| `open_loop` | fine-tuned on randomised synthetic data (matched budget) |
| `closed_loop` | improved by the agent |
| `closed_loop_random` (optional) | the loop with a random policy (isolates the policy's value) |

Results are written to `artifacts/physical_state/reports/experiments/<id>/results.json` and
`report.md`. **Run ≥ 3 seeds before claiming a difference.**

Metric definitions are in `src/physical_state/evaluation/metrics.py`. The headline metric is the
*false-alarm rate under observation shift*: unchanged, observable sequences with non-nominal
conditions that the model calls "changed".

---

## 5. Demo script (≈ 20 minutes)

Before the demo, run the setup once (datasets, a production model, ideally one finished experiment)
so that results pages are populated. Enter your name in the sidebar (needed for approvals).

1. **Overview** (2 min). Expand *System architecture* and walk through the loop. Point at
   *Robustness of the production model*: balanced accuracy drops from test_clean to test_hard to
   held-out combinations. That gap is the research problem.
2. **Perception lab** (4 min). This shows the system can separate a real state change from an
   observation change.
   * Demo 1, physical change *linear*, no conditions: the defect appears at the onset frame, and
     the per-frame curve rises at the onset.
   * Set the change to *none* and add *reflections* at 0.8: the glint looks like a scratch. Is it
     a false alarm? Ground truth says unchanged.
   * Demo 3, *fog* at 1.0 with a crack: ground truth says *not observable*, so the expected
     decision is *ambiguous*. Show the entropy and the escalation.
   * Rain with profile *transient*: rain streaks move between frames while a crack persists, which
     is why the model is temporal.
3. **Scenario explorer** (1 min). Select any scenario. The green bar shows it re-rendered
   bit-exactly from its seed. The *Nominal vs stressed* tab isolates the observation change.
4. **Campaign configuration** (1 min). Choose the preset *Demo 1 · Surface: illumination &
   reflections*. For a quick live run use 2 iterations and 24 scenarios. Validation runs, then
   click **Launch**.
5. **Campaign runner** (3 min). The LangGraph diagram highlights the active node. The *Agent
   decision* table shows which cells were chosen and why (explore vs exploit, posterior failure
   rate). Iteration metrics update live. The campaign stops at **Human approval gate**.
6. **Failure gallery** (2 min). Open a *false state change*: original vs stressed observation,
   ground truth vs prediction, and the uncertainty. Approve or reject a label.
7. **Retraining centre** (3 min). Review the batch: counts, leakage check, family split. Reject any
   case you disagree with, then **Approve batch and resume**. The training monitor shows epochs
   live, and the runner then shows the regression gate verdict (PASS / FAIL / INVALID) with its
   reasons.
8. **Model evaluation** (2 min). Compare the production model and the candidate on val_hard and
   test splits. Show the severity curve, false alarms per condition, the reliability diagram and
   the risk–coverage curve.
9. **Experiments** (2 min). Show the finished experiment: closed vs open loop vs baselines with
   matched budget, and the round-by-round curve. Read the auto-generated interpretation, which
   refuses to over-claim. To show it running live, start the **Quick live demo** preset
   (≈ 10–15 min, fewer epochs and one round) at the beginning of the demo, and come back to it at
   the end. Present the full experiment's numbers, not the quick one's.
10. **Reports** (30 s). Download the campaign report.

If the gate says FAIL, that is a valid outcome: the system refused to replace the model because a
criterion was violated, and the report explains which one.

---

## 6. Known limitations

* **Simulation only.** The environments are procedural 64×64 renderings. Absolute numbers do not
  transfer to real cameras; the contribution is the closed-loop mechanism and its evaluation
  methodology. A sim-to-real check (e.g. DeepPCB template/test pairs) is future work.
* **Small dev profile.** Default splits are a few hundred sequences per environment, so single-seed
  differences of a few points are within noise. Use `--profile final` and ≥ 3 seeds for reported
  results.
* **Cells are single conditions** (plus an optional mild background condition). The agent does not
  search two-condition combinations explicitly; generalisation to combinations is measured with
  `test_hard` and `test_heldout_combo`.
* **Pause and stop act at iteration boundaries.** An iteration or a training run is never
  interrupted mid-way.
* **Simulator labels are exact for the simulator**, but still require human approval before
  retraining (by design). The *automatic_experiment* approval mode exists only for the controlled
  experiment protocol and is recorded as such.
* **Uploaded images in the Perception Lab are out of distribution.** Use them to show
  uncertainty behaviour, not accuracy.
