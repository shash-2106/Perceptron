"""Stream a domain-agnostic Perceptron perception-testing campaign."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.adapters import DrivingAdapter, PCBAdapter
from src.agent.orchestration import build_perception_campaign_graph, make_initial_state
from src.agent.orchestration_state import AgentCampaignConfig
from src.perception.judge import GroqVLMAdjudicator, VLMJudge
from src.storage.hard_case_store import HardCaseStore


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Domain dataset YAML; defaults to the repository config")
    parser.add_argument("--domain", required=True, choices=("driving", "pcb"))
    parser.add_argument(
        "--objective",
        default="improve_robustness",
        choices=("improve_robustness", "discover_failures"),
    )
    parser.add_argument("--campaign-id", default=f"campaign_{uuid.uuid4().hex[:12]}")
    parser.add_argument("--dataset-split", default="val")
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--images-per-iteration", type=int, default=1)
    parser.add_argument("--transforms", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--severity", type=float, default=0.5)
    parser.add_argument("--output-dir", default="artifacts/agent_campaigns")
    parser.add_argument("--checkpoint", help="Optional domain-compatible detector checkpoint override")
    parser.add_argument("--baseline-benchmark", help="Compatible run_benchmark JSON for regression comparison")
    parser.add_argument("--candidate-benchmark", help="Candidate run_benchmark JSON for regression comparison")
    parser.add_argument("--domain-options", help="JSON object of additional adapter-owned settings")
    parser.add_argument("--enable-vlm", action="store_true", help="Opt in to Groq VLM adjudication")
    parser.add_argument("--hard-case-dir", help="Hard-case storage root (used with --enable-vlm)")
    return parser.parse_args()


def _print_update(node: str, update: dict[str, Any]) -> None:
    status = update.get("status")
    stage_status = update.get("stage_status", {}).get(node)
    print(f"[{node}] {stage_status or status or 'completed'}")
    if node == "select_domain_adapter":
        print(f"  Adapter: {update.get('adapter_name')}")
    if node == "generate_scenarios":
        scenarios = update.get("scenarios", [])
        if scenarios:
            print(f"  Iteration: {scenarios[0]['iteration']}")
            print(f"  Transformations: {', '.join(sorted({item['transformation'] for item in scenarios}))}")
        print(
            f"  Generated {len(scenarios)} scenario(s); "
            f"{len(update.get('generation_failures', []))} generation issue(s)"
        )
    if node == "run_inference":
        print(f"  Inference completed for {len(update.get('detections', []))} scenario(s)")
    if node == "analyze_failures":
        print(f"  Analyzed {len(update.get('failure_analysis', []))} scenario(s)")
    if node == "vlm_adjudication":
        decisions = update.get("adjudications", [])
        print(f"  Adjudication records: {len(decisions)}")
    if node == "persist_hard_cases":
        records = update.get("hard_case_results", [])
        print(f"  Hard-case storage results: {len(records)}")
    if node == "evaluate_results":
        print(f"  Evaluation status: {update.get('evaluation_result', {}).get('status')}")
    if node == "regression_gate":
        print(f"  Regression status: {update.get('regression_result', {}).get('status')}")
    if node == "adaptive_decision":
        decision = update.get("adaptive_decision", {})
        print(
            f"  Next condition: {', '.join(decision.get('selected_transformations', []))}; "
            f"severity={decision.get('severity')}; strategy={decision.get('strategy')}"
        )
        print(f"  Reason: {decision.get('reason')}")
    if node == "finalize_campaign":
        report = update.get("final_report", {})
        print(f"Campaign status: {report.get('status')}")
        if report.get("errors"):
            for error in report["errors"]:
                print(f"ERROR [{error.get('stage')}]: {error.get('message')}", file=sys.stderr)
        if report.get("warnings"):
            for warning in report["warnings"]:
                print(f"WARNING [{warning.get('stage')}]: {warning.get('reason')}", file=sys.stderr)
        if report.get("artifact_dir"):
            print(f"Campaign artifacts: {report['artifact_dir']}")


def main() -> int:
    args = _arguments()
    adapter_types = {"driving": DrivingAdapter, "pcb": PCBAdapter}
    adapter_type = adapter_types[args.domain]
    dataset_config = args.config or adapter_type.default_config
    transforms = args.transforms or list(adapter_type.default_transformations)
    try:
        domain_options = {} if args.domain_options is None else json.loads(args.domain_options)
        if not isinstance(domain_options, dict):
            raise ValueError("--domain-options must decode to a JSON object")
        config = AgentCampaignConfig(
            campaign_id=args.campaign_id,
            domain=args.domain,
            objective=args.objective,
            max_iterations=args.max_iterations,
            dataset_config=dataset_config,
            dataset_split=args.dataset_split,
            transformations=transforms,
            images_per_iteration=args.images_per_iteration,
            seed=args.seed,
            severity=args.severity,
            output_dir=args.output_dir,
            checkpoint_path=args.checkpoint,
            baseline_benchmark=args.baseline_benchmark,
            candidate_benchmark=args.candidate_benchmark,
            domain_options=domain_options,
        )
        if args.enable_vlm:
            judge = VLMJudge(adjudicator=GroqVLMAdjudicator())
            hard_case_store = HardCaseStore(
                args.hard_case_dir or str(Path(args.output_dir) / "hard_cases")
            )
            adapters = {
                "driving": DrivingAdapter(judge=judge, hard_case_store=hard_case_store),
                "pcb": PCBAdapter(judge=judge, hard_case_store=hard_case_store),
            }
        else:
            adapters = {"driving": DrivingAdapter(), "pcb": PCBAdapter()}
        graph = build_perception_campaign_graph(adapters)
    except Exception as exc:
        print(f"Could not configure campaign: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"Campaign ID: {config.campaign_id}")
    print(f"Domain: {config.domain}; objective: {config.objective}")
    try:
        for event in graph.stream(make_initial_state(config), stream_mode="updates"):
            for node, update in event.items():
                _print_update(node, update)
    except Exception as exc:
        print(f"Campaign graph execution failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    final_report_path = Path(config.output_dir) / config.campaign_id / "final_report.json"
    if final_report_path.is_file():
        report = json.loads(final_report_path.read_text(encoding="utf-8"))
        print(f"Final report: {final_report_path.resolve()}")
        if report.get("status") in {
            "failed",
            "completed_with_errors",
            "completed_with_regression_failure",
            "completed_with_invalid_regression",
        }:
            return 1
        return 0
    print("Campaign graph ended without a final report.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
