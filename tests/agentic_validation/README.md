# Agentic orchestration validation suite

Run this suite and the complete repository suite from the repository root:

```powershell
python -m pytest tests/agentic_validation -v
python -m pytest -q
```

## What this validates

- `test_shared_graph_architecture.py` checks the single `build_perception_campaign_graph` factory, adapter contract conformance, domain injection, unsupported-domain rejection, and absence of driving/PCB-specific services and transform names in the shared graph implementation.
- `test_mock_third_domain.py` defines `IndustrialInspectionAdapter` only in this test package. It creates a tiny synthetic image dataset in `tmp_path`, runs its mock scenario generator and mock detector through the actual shared LangGraph, and verifies adapter selection, multiple iterations, termination, persisted artifacts, and an unchanged graph node set. It is an extensibility test only; it does not imply production support for industrial inspection.
- `test_driving_adapter.py` verifies repository defaults and transformations; when IDD-AW is installed, it reads the actual YAML and validation split. Inference shape tests use a deterministic fake detector.
- `test_pcb_adapter.py` verifies PCB defaults and transformation compatibility and checks the real dataset configuration when the configured split is installed. A temporary synthetic YOLO fixture and fake detector exercise label/detection conventions if the real split is unavailable.
- `test_iteration_and_routing.py` verifies single/multiple iteration routing, state preservation, history, and final report creation using the test-only domain and actual graph.
- `test_failure_handling.py` injects generator, detector, analysis, adjudication, hard-case persistence, and evaluation failures to verify stage-specific failure records. It also checks the no-VLM path and missing-regression-input status.
- `test_campaign_state_and_history.py` checks campaign resumption and JSON-safe state references.

The driving and PCB unit tests use mocked detector inference; these must not be reported as real model-evaluation runs. Dataset/checkpoint presence tests inspect the repository paths but do not perform real inference. Full real inference requires the relevant data and checkpoints and is not executed by this suite. In this repository, the PCB config/checkpoint exist but `data/processed/pcb` is absent, so the real PCB dataset test is skipped with that limitation.

## Evidence limits

The third-domain detector and generator are deliberately small deterministic test doubles. They demonstrate that the shared graph can accept an adapter through its existing mapping injection point without changing the graph nodes/edges. They do not prove compatibility with a real industrial dataset, detector, benchmark, or annotation system. The production campaign CLI remains restricted to the implemented `driving` and `pcb` adapters.
