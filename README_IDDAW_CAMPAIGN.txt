IDD-AW dataset-backed LangGraph campaign patch

What this adds:
- src/agent/idd_aw_dataset_graph.py: LangGraph workflow over actual IDD-AW images and labels.
- scripts/run_idd_aw_campaign.py: CLI runner.

Run from the repository root with the project's activated virtual environment:

  python -m scripts.run_idd_aw_campaign --config configs/domain2_idd.yaml --split val --max-iterations 10 --seed 42

This uses real images from data/processed/idd_aw/images/val and matching YOLO labels.
It creates transformed copies under artifacts/idd_aw_campaigns/<campaign-id>/ and
copies labels into labels_candidate/ without modifying the source dataset.

Optional real inference (ONLY if a compatible IDD-AW checkpoint exists):

  python -m scripts.run_idd_aw_campaign --config configs/domain2_idd.yaml --split val --max-iterations 10 --weights path/to/driving_best.pt

The checkpoint's class-name order must exactly match configs/domain2_idd.yaml. A PCB
checkpoint is rejected by the class-map check. If --weights is omitted, the graph
still creates real IDD-AW transformed scenarios, but explicitly skips inference.

Important scientific limitation:
- Copied labels are candidate labels. Fog/rain/low-light/blur can hide objects even
  though image geometry is unchanged. Review labels before quantitative scoring or
  retraining.
- The graph does not claim mAP/precision/recall when inference is unavailable.
- It does not train or fine-tune any model.

Dependencies already listed in requirements.txt include langgraph, pyyaml,
opencv-python and ultralytics. Install project requirements in the activated venv
if any import is missing: python -m pip install -r requirements.txt

This patch also fixes the existing scenario_generator source-image lookup: it now
uses the YAML's configured `train: images/train` split rather than assuming a
`<dataset-root>/train` directory.
