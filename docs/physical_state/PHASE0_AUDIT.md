# Phase 0 — Research Interpretation, Source Reconciliation, Audit and Roadmap

Status: Phase 0 deliverable (2026-11-18). No experimental result in this document
is measured; every number below is a design parameter or an existing repository
figure that is explicitly attributed.

---

## 1. What the project is trying to solve

A camera image changes for two independent reasons:

1. **The physical state changed** — a scratch appeared, a crack grew, a surface
   was contaminated.
2. **The observation changed** — the light moved, the camera shook, fog rolled
   in, a reflection appeared, the conveyor sped up.

A conventional anomaly detector answers *"does this look different from what I
have seen?"* and therefore raises alarms for reason 2. The project builds a
system that answers two coupled questions:

- **Q1 (perception):** has the *physical state* changed, or only the
  *observation*? If the state changed: what type, how severe, since when, and
  how confident am I?
- **Q2 (self-improvement):** under which state × observation combinations does
  my answer to Q1 still fail, and can I generate exactly those cases in a
  simulator, learn from them, and verify that I improved without regressing?

The research claim to be tested (PDF §9) is that a **closed-loop** agent —
simulator as queryable world model → test → mine failures → retrain → regression
check — yields more reliable state perception under observation shift than
(a) frame-level anomaly detection and (b) open-loop synthetic training **with the
same data budget**. The project must be able to report a negative result honestly.

---

## 2. Source reconciliation

### 2.1 Availability of the sources

| Source | Status |
|---|---|
| `Perception of Physical State Under Changing Observation Conditions (1).pdf` | Read in full (6 pages). Not present in the repo (`*.pdf` is git-ignored). |
| `Perceptron_Synopsis.docx` | **Not found** in the project directory or parent folders. |

Because the synopsis is unavailable, its content is **reconstructed** from the
repository, which visibly implements it: `README.md`, `docs/*.md`, configs and
code (YOLOv8, DeepPCB, IDD-AW, NVIDIA Cosmos, VLM judge, hard-case store,
LangGraph, regression gate, Streamlit). Every "synopsis" statement below should
be checked against the real document once it is added to the repo; this section
will be revised then.

### 2.2 Where the documents agree

Both describe the same closed loop: generate hard scenarios → run the perception
model → identify failures → store hard cases → controlled retraining →
regression evaluation → next iteration. Both require procedural/synthetic
scenario generation, severity control, hard-case storage, a human gate before
retraining, and a dashboard.

### 2.3 Where they differ (explicit contradictions)

| # | Topic | Synopsis (as implemented in repo) | PDF | Resolution |
|---|---|---|---|---|
| C1 | Perception task | Object detection (YOLOv8, boxes, mAP) | Physical-state estimation: change / no change, type, severity, temporal estimate | **PDF.** Boxes on cars/pedestrians do not measure state-vs-observation disambiguation. |
| C2 | Domains | DeepPCB (industrial) + IDD-AW (driving), 2 real datasets | 3 simulated environments: moving surface, rotating component, outdoor structure | **PDF** for the research system. Driving has no "physical state" in the PDF's sense. |
| C3 | Source of variation | Real images + post-hoc corruptions; labels *inherited* | Simulator with **independently controllable** state and observation; ground truth *generated* | **PDF.** Inherited labels cannot express "the state changed"; the repo itself flags them `inherited_needs_visual_review`. |
| C4 | Scenario generator | Cosmos generative API, procedural fallback | Simulator as active world model | Procedural simulator is primary; generator interface left open for future backends. Cosmos excluded from the core (cost, no ground truth). |
| C5 | Failure verification | VLM judge (Groq) | Simulator ground truth | Simulator ground truth plus automatic consistency/visibility checks. VLM excluded from the core. |
| C6 | Agent "brain" | LLM controller (Groq LLaMA) | Unspecified; evidence-driven search | Deterministic, logged, seeded policy (reproducibility). An LLM may later *narrate* decisions, never make them. |
| C7 | Temporal reasoning | Single images | Sequences, temporal persistence, context/operating information | **PDF.** |
| C8 | Uncertainty | Not specified (VLM partly fills this role) | Uncertainty estimation, calibration, selective escalation | **PDF.** |
| C9 | Metrics | Precision, recall, mAP | False-alarm rate under shift, missed changes, time-to-detection, localisation, calibration, iteration-wise gain | **PDF.** |
| C10 | Baselines | Baseline vs. retrained detector | Frame-only anomaly detection, open-loop synthetic training | **PDF**, with a *matched data budget* control (§5.4). |

### 2.4 Retained / adapted / excluded

**Retained (unchanged, still working):** the entire existing YOLO detection track
— IDD-AW and PCB adapters, shared detection graph, procedural corruption engine,
hard-case store, curator/splitter/exporter/validator, campaign service and
dashboard. It stays as the project's **real-data track**, supporting PDF §8
("extension to real industrial datasets"). It is not modified by this work.

**Adapted (patterns reused, new code):**

- Graph conventions: guarded nodes, per-stage status, atomic JSON artifacts,
  ordered event stream, persisted campaign history.
- Adaptive-decision record (`AdaptiveDecision`: evidence, sufficiency, strategy,
  seed, tie-break key), generalised from detection TP/FP/FN to state-estimation
  failure rates.
- Regression gate semantics PASS / FAIL / INVALID with explicit compatibility
  checks.
- SHA-256 de-duplication and provenance in the hard-case store.

**Excluded from the research core (with reason):**

- YOLOv8 / mAP for the three demonstrations — wrong task (C1).
- IDD-AW for the three demonstrations — wrong domain (C2). It remains in the
  real-data track.
- DeepPCB as training data for Demo 1 — no observation variation and no
  temporal sequences. It is a candidate for a future **sim-to-real** check,
  because its template/test pairs are genuine change-detection data.
- Cosmos and the VLM judge — paid or variable services, unnecessary when the
  simulator provides exact ground truth.
- LLM decision-making — not reproducible under fixed seeds.

---

## 3. Existing implementation audit

Baseline test run on this machine: **246 passed, 8 skipped** (`pytest -q`,
Python 3.13.0, CPU-only torch 2.15.0).

| Area | Files | State | Relevance to the PDF system |
|---|---|---|---|
| Shared LangGraph campaign graph | `src/agent/orchestration.py`, `orchestration_state.py`, `adapters/` | Mature, tested, real | Pattern reuse. Its evidence and policy are box-matching specific (`aggregate_paired_evidence`). It has no retrain / approval / model-registration nodes. |
| Older LLM graph | `src/agent/graph.py`, `nodes.py`, `tools.py` | observe→decide→execute with Groq | Superseded; not reused. |
| Adaptive policy | `src/agent/adaptive_policy.py` | Deterministic; ranks transforms by degradation | Concept reused; metric basis must change. |
| Procedural corruptions | `src/generation/procedural.py`, `core_generator.py` | Fog, rain, glare, low light, occlusion; PCB lighting, reflections, blur, occlusion | Ideas reusable for the outdoor simulator's observation layer; operates on real images, so it cannot change physical state. |
| Perception | `src/perception/detector.py`, `matching.py` | YOLO wrapper, box matching | Not applicable to state estimation. |
| Hard-case storage | `src/storage/hard_case_store.py`, `queries.py` | SQLite, SHA-256, integrity check | Box-oriented schema; a sequence/state schema is needed. |
| Dataset curation | `src/dataset/*` | Splitter, exporter, leakage validator for YOLO | Leakage ideas reused; YOLO export not applicable. |
| Regression gate | `src/evaluation/regression_gate.py` | PASS/FAIL/INVALID on detection metrics | **Defect:** missing `experiment`/`artifacts`/`evaluation` keys raise `KeyError` instead of returning INVALID. |
| Training | `src/training/trainer.py`, `dataset_builder.py`, `yolo_converter.py` | **Uncommitted local edits.** The first two contain bare calls to undefined functions (`train_candidate(...)`, `build_hard_case_dataset(...)`), so importing them raises `NameError`. | No retraining exists anywhere in the repo, so the loop is **not yet closed**. Left untouched; flagged for the owner. |
| Dashboard | `src/dashboard/app.py` (+ uncommitted restyle), `campaign_service.py` | Real IDD-AW campaign runner | Left untouched. The new system gets its own pages (§7). |
| Environment | `requirements.txt` | Pins `numpy<2`, but the venv runs numpy 2.5.4. torch and scikit-learn are not listed. | Fix in Phase 1 by adding torch. The numpy pin change is proposed, not applied, since it affects teammates. |
| Data | `data/processed/idd_aw` present; PCB data absent | — | The new system needs no external data. |

README claims to check: "Phase 5 — Retraining pipeline: Completed" is not
accurate. Curation and export exist, but no retraining code runs.

---

## 4. Final system architecture

### 4.1 Overview

```
                 ┌────────────────────────── WORLD MODEL (simulator) ───────────────────────────┐
                 │  ScenarioSpec = PhysicalState(type, severity, onset, progression, location)   │
                 │               ⊥ ObservationState(conditions × severity × temporal profile)    │
                 │  render_state() → apply_observation() → sensor_model() → frames + GT + masks  │
                 │  Adapters: SurfaceSim │ RotatingComponentSim │ OutdoorStructureSim            │
                 └──────────────▲───────────────────────────────────────┬────────────────────────┘
                   query(spec)  │                                       │ sequence + context + GT
┌────────────── CLOSED-LOOP AGENT (LangGraph) ───────────┐              ▼
│ init → validate → select adapter → load model          │   ┌────── PERCEPTION ENGINE (PyTorch, CPU) ─────┐
│  → propose scenarios (policy) → simulate ─────────────────▶│ frame encoder (small CNN, shared weights)    │
│  → infer → evaluate → analyse failures → uncertainty   │   │  + reference-frame difference features       │
│  → mine & verify hard cases → persist (SQLite, SHA-256)│   │ temporal GRU + context vector (speed, rpm…)  │
│  → update policy evidence → continue? ─┐               │   │ heads: change? │ type │ severity │ per-frame │
│        ┌──────────────── yes ──────────┘               │   │        onset │ coarse defect mask            │
│        ▼ no / budget reached                           │   │ uncertainty: MC-dropout entropy + MI,        │
│  prepare retraining set (dedupe, leakage-safe split)   │   │   temperature scaling → escalate if ambiguous│
│  → HUMAN APPROVAL (LangGraph interrupt) → retrain      │   └──────────────────────────────────────────────┘
│  → regression gate on fixed clean + held-out hard sets │
│     PASS → register model │ FAIL/INVALID → keep current│
│  → next campaign round → final report                  │
└────────────────────────────────────────────────────────┘
       ▲ SQLite: campaigns, iterations, samples, predictions, hard cases, decisions, models, regressions
       └ Streamlit dashboard reads the same DB and artifacts. It never computes results itself.
```

### 4.2 Key design decisions

**D1 — State and observation are separate generative stages.** The simulator
renders the physical state in *object coordinates* (which move with the surface
or rotate with the component). Observation effects are then applied in *image
space*, and the sensor model last. Ground-truth masks follow the same geometric
transforms, so labels are regenerated rather than inherited. This resolves C3 and
the prompt's "geometry-modifying transforms" rule by construction.

**D2 — Deliberate confounders.** Each simulator includes observation effects that
*mimic* defects: specular streaks that look like scratches, shadow edges that look
like cracks, rain streaks, warm illumination tints that resemble contamination,
and occluder edges. Without confounders the task is trivially separable and the
loop has nothing to discover. This is the single most important research design
choice.

**D3 — Observability-aware ground truth.** For every frame the simulator computes
the defect's *visibility*: the unoccluded fraction of the mask and its
contrast-to-noise ratio after the observation stage. A defect that is present but
physically invisible is labelled `state_changed = true, observable = false`. The
correct output for it is **escalation (ambiguous)**, not "normal" and not a
confident "defect". This implements "a defect that becomes visually difficult to
observe should not simply be ignored". It also prevents the loop from training the
model to hallucinate defects it cannot see.

**D4 — Unified defect taxonomy and one shared estimator.** The PDF says the agent
"improve[s] the shared estimator". Proposed label space:
`none, linear (scratch / crack), area (contamination / staining / corrosion),
material_loss (tear / chip / pitting / spalling), deformation`. One model is
trained jointly on all three scenarios, with the scenario ID in its context
vector. Per-scenario models are run as an ablation. A shared model also makes the
regression gate meaningful: improving Demo 1 must not degrade Demos 2 and 3.

**D5 — Context information is realistic and partial.** The model receives
operating information a real system would know — conveyor speed, rotor RPM, a
noisy ambient-light reading, time of day — and is never given the hidden nuisance
parameters (reflection strength, fog density). An ablation removes context.

**D6 — Deterministic, evidence-driven policy.** The observation space is
discretised into cells: (scenario, nuisance condition, nuisance severity bin,
defect type, defect severity bin, temporal profile). Each cell keeps a
Beta(α, β) posterior over the current model's failure rate. Selection uses
seeded **Thompson sampling**: high posterior failure rates are exploited and
untested cells are explored through the prior, so missing evidence is never
read as zero. Around failing parameter vectors, a seeded local search refines
the parameters (hunting). Every decision is logged with its evidence, posterior
and reason. A model update resets the posteriors to a discounted prior, because
failures are relative to the *current* model.

**D7 — Matched data budget.** The closed loop receives no more training samples
than the open-loop baseline; only *which* samples differs. Without this control,
any gain is confounded with dataset size.

**D8 — Test isolation.** Seeds come from disjoint, hashed namespaces
(`train`, `val`, `loop`, `test_clean`, `test_hard`, `test_heldout_combo`). The
"held-out combination" test set contains condition pairs the policy is
**forbidden** to query. It measures whether the loop generalises or merely
memorises the cells it searched. A sample ID is the SHA-256 of
(scenario, spec, seed, generator version). Leakage checks assert empty
intersections. Hard cases are split by scenario family (parent seed), so
variants of one scenario never straddle train and validation.

**D9 — Human gate without fake trust.** Simulator labels receive the status
`auto_verified_simulator`, never `human_approved`. Retraining requires a human to
approve the *batch*, either in the dashboard or through the CLI, and the approval
is recorded with reviewer and timestamp. The gate is a LangGraph `interrupt()`
with a SQLite checkpointer, so a campaign can pause there and resume after
approval. The same mechanism provides pause and resume at iteration boundaries.

**D10 — The regression gate compares like with like.** It returns INVALID if the
evaluation sets' hashes, generator version or metric definitions differ. It
returns FAIL if clean-set performance (any scenario) drops beyond tolerance, or
if the hard-set false-alarm rate or miss rate gets worse. It returns PASS only
otherwise, and only then is the candidate registered. All checkpoints are kept.

### 4.3 Why a separate graph instead of extending the detection graph

The detection graph's unit of evidence is a box match on an inherited label. The
new system's unit is a labelled *sequence* with state, observability and
uncertainty, and it needs nodes the detection graph lacks (approval interrupt,
retrain, regression, register). Forcing both through one `dict`-typed adapter
contract would weaken both and risk the 246 passing tests and a teammate's
in-progress dashboard work. The new graph follows the same conventions, and its
`ScenarioAdapter` interface is what the three simulators share. Adding a fourth
environment means adding one adapter class and no graph changes.

---

## 5. Technology choices

| Need | Choice | Why |
|---|---|---|
| Simulation | NumPy + OpenCV procedural rendering | Local, fast, deterministic, exact masks, no GPU |
| Model | PyTorch (installed: 2.15 CPU) — small CNN encoder (~0.2–0.5 M params) + GRU | Trainable on a laptop CPU; pretrained ResNet would be heavier and is unnecessary for 64×64 synthetic frames (kept as an optional encoder) |
| Uncertainty | MC dropout (entropy + mutual information), temperature scaling; deep ensemble (3) optional | Cheap with a small model; separates aleatoric from epistemic uncertainty |
| Orchestration | LangGraph 1.2 + `langgraph-checkpoint-sqlite` (installed) | Conditional edges, `interrupt()` for human approval, durable pause/resume |
| Config / validation | Pydantic v2 + YAML | Already the repo standard |
| Storage | SQLite (stdlib) | Required; single file; the dashboard reads it directly |
| Metrics | NumPy implementations, with scikit-learn for AUROC/AUPRC (added in Phase 6) | Transparent definitions |
| Dashboard | Streamlit + Plotly (installed) | Repo standard |
| Tests | pytest | Repo standard |
| Not used | FastAPI (the existing campaign service already covers background runs), Cosmos, Groq, YOLO for the demos | No justified need in the core |

Frame defaults: 64×64 RGB, sequence length T = 8 (configurable). Development runs
use about 300 sequences per scenario and split. Final runs size is configurable
and will be set from timing measured in Phase 3, not guessed.

---

## 6. Requirements traceability matrix

| PDF objective / requirement | Module(s) (`src/physical_state/…`) | Verified by |
|---|---|---|
| O1 sequential observations + context, temporal state estimate | `simulation/*`, `perception/temporal_model.py`, `perception/state_estimator.py` | `test_simulation.py`, `test_perception.py` |
| O2 separate state change from observation change | `simulation/base.py` (D1, D2), estimator heads, failure taxonomy | false-alarm-under-shift metric; `test_failure_mining.py` |
| O3 simulator as queryable world model | `simulation/base.py::query(spec)`, `agent/adaptive_policy.py` | `test_agent.py` (policy actually changes the next specs) |
| O4 evaluate, mine failures, retrain on synthetic labels | `evaluation/failure_analyzer.py`, `hard_cases/*`, `training/retraining.py` | `test_failure_mining.py`, `test_retraining.py` |
| O5 temporal reasoning, context, uncertainty, escalation | `perception/uncertainty.py`, `perception/inference.py` | ECE/Brier/risk–coverage tests on fixtures |
| O6 same core across three scenarios | `simulation/adapters.py` (ScenarioAdapter), one graph | `test_agent.py` parametrised over all three adapters |
| O7 accuracy, false alarms, localisation, calibration, TTD, robustness vs. shift, iteration gain | `evaluation/metrics.py`, `evaluation/experiment_runner.py` | metric unit tests against hand-computed values |
| Outcome 4 baselines (frame-only, open-loop) | `training/baselines.py`, `evaluation/experiment_runner.py` | matched-budget assertion in the runner |
| Outcome 7 interpretable event history | `storage/database.py` (events, decisions), dashboard | `test_storage.py` |
| Regression PASS/FAIL/INVALID | `evaluation/regression.py` | `test_regression.py` (incl. INVALID on mismatched eval hash) |
| Leakage prevention | `core/seeding.py` namespaces, `hard_cases/splitter.py` | `test_retraining.py` leakage assertions |
| Reproducibility | `core/seeding.py`, generator version in sample hash | same-seed → identical bytes test |

---

## 7. Directory structure (new code only; existing tree untouched)

```
configs/physical_state/        settings.yaml, scenarios.yaml, model.yaml, training.yaml
src/physical_state/
  core/        schemas.py, config.py, seeding.py, logging_setup.py, exceptions.py
  simulation/  base.py, surface.py, rotating.py, outdoor.py, observation.py, adapters.py, visualize.py
  perception/  encoder.py, temporal_model.py, state_estimator.py, uncertainty.py, inference.py, checkpoints.py
  agent/       graph.py, nodes.py, adaptive_policy.py, campaign_runner.py
  evaluation/  metrics.py, failure_analyzer.py, robustness.py, regression.py, experiment_runner.py
  hard_cases/  miner.py, curator.py, splitter.py, exporter.py
  training/    dataset.py, trainer.py, retraining.py, baselines.py, model_comparison.py
  storage/     database.py, artifacts.py
  dashboard/   app.py + pages/ (overview, campaigns, lab, explorer, failures, evaluation, retraining, reports)
tests/physical_state/          one test module per package
artifacts/physical_state/      generated data, campaigns, checkpoints, reports (git-ignored)
docs/physical_state/           this audit, architecture, experiment protocol, results
```

`src/physical_state/` is a separate package so that it never collides with the
detection track's `src/perception`, `src/training` and `src/storage`.

---

## 8. Minimum working prototype vs. complete research implementation

**MVP (demonstrable end-to-end, CPU, hours of compute):**
all three simulators with independent state/observation control and confounders;
the CNN+GRU estimator with change, type and severity heads and MC-dropout
uncertainty; the LangGraph loop with Thompson-sampling selection, mining, SQLite
store, human approval, one retrain and the regression gate; the frame-only
baseline; one closed-loop vs. open-loop comparison at matched budget on one
seed; and the core dashboard pages (overview, runner, failures/approval, lab).

**Complete implementation:**
per-frame onset head and time-to-detection; coarse localisation head (IoU);
temperature scaling and reliability diagrams; risk–coverage curves; ablations
(no temporal, no context, no reference frame, per-scenario vs. shared model);
the held-out-combination generalisation test; at least 3 seeds per experiment
with confidence intervals; severity-sweep robustness curves; iteration-wise gain
curves; full dashboard and downloadable reports; optional deep ensemble; and an
optional DeepPCB sim-to-real sanity check.

**Realistic on limited compute:** everything above. The model is deliberately
small and frames are 64×64. The expensive part is repeated retraining (every
loop round × seeds × baselines), so experiment size is driven by measured
epoch time. If a laptop is too slow for the multi-seed final runs, the same
config runs unchanged on free Colab CPU or GPU.

---

## 9. Roadmap

| Phase | Content | Exit criterion |
|---|---|---|
| 1 Foundation | package, Pydantic schemas, YAML configs, seed namespaces, logging, SQLite schema, requirements | foundation tests pass; existing 246 still pass |
| 2 Simulation | three simulators, observation layer, confounders, visibility GT, contact sheets | same seed ⇒ identical bytes; state ⊥ observation tests; visual inspection |
| 3 Perception | dataset loader, encoder, GRU, heads, MC dropout, trainer, inference; train initial model | **measured** clean/val metrics recorded; predictions inspected, not just "runs" |
| 4 Closed loop | LangGraph graph, policy, failure analyser, miner, DB persistence | multi-iteration campaign whose policy demonstrably changes the queried cells |
| 5 Curation & retraining | dedupe, approval, leakage-safe split, retrain, checkpoints, regression gate | one full approved retrain cycle with a PASS/FAIL/INVALID record |
| 6 Experiments | baselines, matched budget, held-out combos, seeds, ablations, charts | metrics JSON + figures; measured vs. expected clearly separated |
| 7 Dashboard | all sections wired to DB and backend | every control exercised manually and by smoke tests |
| 8 Validation & docs | full test pass, reproducibility, leakage, README, demo script | clean reproduction from a fresh clone |

---

## 10. Technical risks

| Risk | Mitigation |
|---|---|
| Simulator too easy, so the loop finds nothing and the claim is untestable | Confounders (D2); calibrate difficulty so the baseline is clearly imperfect before running the loop |
| Simulator too hard or ill-posed (invisible defects labelled as defects) | Visibility-aware GT and escalation (D3) |
| Gains confounded with data volume | Matched budget (D7) |
| Loop overfits the cells it searched | Held-out-combination test (D8); clean-set regression |
| Catastrophic forgetting after hard-case retraining | Retrain on base + hard mixture (replay), clean regression on all scenarios |
| Overconfident softmax mistaken for uncertainty | Separate calibration evaluation (ECE, reliability, risk–coverage) |
| CPU time for multi-seed experiments | Small model, cached uint8 shards, configurable sizes, Colab fallback |
| Results look like a sim-only artefact | State this limitation openly; optional DeepPCB sanity check; the real-data track remains |
| Conflict with teammates' uncommitted work | New package; no edits to existing modules without agreement |

---

## 11. Open items for the project owner (none blocking)

1. Add `Perceptron_Synopsis.docx` to the repo (or `docs/`) so §2 can be verified
   against the real text.
2. The uncommitted `src/training/trainer.py` and `dataset_builder.py` raise
   `NameError` on import. Whoever owns them should finish or revert them; they
   are not used by the new system.
3. `requirements.txt` pins `numpy<2`, but the working venv uses numpy 2.5.4.
   Suggest relaxing the pin after the team confirms.
4. `evaluation/regression_gate.py` raises `KeyError` on incomplete reports
   instead of returning INVALID (detection track; not changed here).

---

## 12. Implementation checklist

- [x] Phase 0 — audit, reconciliation, architecture, roadmap
- [x] Phase 1 — foundation (configs, schemas, seeding, logging, SQLite store, CLI; 40 tests; full suite 286 passed / 8 skipped)
- [x] Phase 2 — simulation engine (3 environments, confounders, visibility-aware ground truth, contact sheets)
- [x] Phase 3 — perception engine + initial baseline (CNN+GRU, MC dropout, temperature scaling, cost-based escalation)
- [x] Phase 4 — closed-loop agent (21-node LangGraph, Thompson-sampling policy, pause/resume/stop)
- [x] Phase 5 — curation, approval, retraining, regression (leakage check, family split, human interrupt, PASS/FAIL/INVALID)
- [x] Phase 6 — experiment protocol (frame-only, temporal, open-loop matched budget, closed loop, optional random policy)
- [x] Phase 7 — dashboard (11 pages, all backed by real jobs/DB; AppTest smoke tests)
- [ ] Phase 8 — final validation and documentation (see docs/physical_state/README.md)

Deviation from this plan, recorded: the escalation threshold is tuned by minimising a
selective-prediction cost (wrong claim = 1, review = `abstention_cost`) instead of three-way
accuracy, because unobservable cases are rare (~4 %) and accuracy-tuning never escalated.
