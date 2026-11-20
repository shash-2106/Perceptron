"""Campaign and experiment reports (JSON + Markdown), built only from recorded data."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.physical_state.core.schemas import utc_now
from src.physical_state.runtime import AppContext


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def campaign_report(ctx: AppContext, campaign_id: str) -> dict[str, Any]:
    db = ctx.database
    campaign = db.get_campaign(campaign_id)
    if campaign is None:
        raise ValueError(f"Unknown campaign {campaign_id}")
    iterations = db.list_iterations(campaign_id)
    decisions = db.list_decisions(campaign_id)
    cases = db.list_hard_cases(campaign_id=campaign_id)
    runs = [r for r in db.list_training_runs() if r["manifest"].get("campaign_id") == campaign_id]
    candidates = {r["candidate_version"] for r in runs if r["candidate_version"]}
    regressions = [r for r in db.list_regressions() if r["candidate_version"] in candidates]
    summary = campaign.get("summary") or {}

    conclusions: list[str] = []
    rates = [(i["iteration"], (i["metrics"] or {}).get("policy_failure_rate")) for i in iterations if i["metrics"]]
    if rates:
        conclusions.append(
            f"{len(rates)} testing iteration(s) ran; the share of tested sequences that were state-vs-observation "
            f"failures went {' → '.join(_fmt(r, 2) for _, r in rates)}. The policy deliberately moves toward "
            f"conditions where the model fails, so a rising rate means the search is finding weaknesses, not that "
            f"the model got worse.")
    if cases:
        by_category = Counter(c["failure_category"] for c in cases)
        conclusions.append(f"{len(cases)} unique hard cases were mined and verified by re-rendering "
                           f"({', '.join(f'{k}: {v}' for k, v in by_category.most_common())}).")
    for regression in sorted(regressions, key=lambda r: r["regression_id"]):
        report = regression["report"]
        head = report.get("headline", {})
        before = head.get("baseline", {}).get("val_hard", {}).get("balanced_accuracy")
        after = head.get("candidate", {}).get("val_hard", {}).get("balanced_accuracy")
        fa_before = head.get("baseline", {}).get("val_hard", {}).get("false_alarm_rate_under_shift")
        fa_after = head.get("candidate", {}).get("val_hard", {}).get("false_alarm_rate_under_shift")
        text = (f"Candidate {regression['candidate_version']} vs {regression['baseline_version']}: regression gate "
                f"**{regression['status']}**. Hard-condition validation balanced accuracy {_fmt(before)} → "
                f"{_fmt(after)}; false-alarm rate under observation shift {_fmt(fa_before)} → {_fmt(fa_after)}.")
        if regression["status"] != "PASS":
            text += f" Reasons: {'; '.join(report.get('reasons', [])) or 'see checks'}. The current model was kept."
        conclusions.append(text)
    if not regressions:
        conclusions.append("No retrained model was evaluated in this campaign, so no improvement is claimed.")
    elif not any(r["status"] == "PASS" for r in regressions):
        conclusions.append("No candidate passed the regression gate; this campaign provides no evidence of improvement.")
    else:
        conclusions.append("Improvement claims above refer to the validation splits used by the gate. Independent "
                           "test-set results are produced by the experiment protocol (Experiments page).")

    return {
        "report_type": "campaign", "generated_at": utc_now(), "campaign": {
            k: campaign[k] for k in ("campaign_id", "environment", "objective", "status", "model_version",
                                     "created_at", "updated_at")},
        "configuration": campaign["config"], "summary": summary,
        "iterations": [{"iteration": i["iteration"], "status": i["status"], "model_version": i["model_version"],
                        **({k: i["metrics"].get(k) for k in ("round", "samples", "policy_failures",
                                                              "policy_failure_rate", "failure_counts", "metrics",
                                                              "uncertainty", "decision_summary",
                                                              "by_condition_failures")} if i["metrics"] else {})}
                       for i in iterations],
        "decisions": [d["decision"] for d in decisions],
        "hard_cases": {"total": len(cases), "by_category": dict(Counter(c["failure_category"] for c in cases)),
                       "by_environment": dict(Counter(c["environment"] for c in cases)),
                       "by_status": dict(Counter(c["label_status"] for c in cases))},
        "training_runs": [{k: r[k] for k in ("run_id", "parent_version", "candidate_version", "status", "error")}
                          | {"counts": r["manifest"].get("counts"), "approval": r["approval"]} for r in runs],
        "regressions": [{"candidate": r["candidate_version"], "baseline": r["baseline_version"], "status": r["status"],
                         "reasons": r["report"].get("reasons"), "checks": r["report"].get("checks")}
                        for r in regressions],
        "conclusions": conclusions,
    }


def campaign_markdown(report: dict[str, Any]) -> str:
    c = report["campaign"]
    cfg = report["configuration"]
    lines = [f"# Campaign report: {c['campaign_id']}", "",
             f"Generated {report['generated_at']}. Status: **{c['status']}**. Final model: `{c['model_version']}`.", "",
             "## Configuration", "", "| Setting | Value |", "|---|---|"]
    for key in ("environments", "objective", "testing_mode", "max_iterations", "scenarios_per_iteration",
                "cells_per_iteration", "conditions", "physical_states", "severity_min", "severity_max",
                "retraining_rounds", "approval_mode", "seed"):
        lines.append(f"| {key} | {cfg.get(key)} |")
    lines += ["", "## Iterations", "",
              "| Iter | Round | Model | Samples | Failures | Failure rate | False alarms (shift) | Miss rate | Escalated |",
              "|---|---|---|---|---|---|---|---|---|"]
    for item in report["iterations"]:
        metrics = item.get("metrics") or {}
        lines.append(f"| {item['iteration']} | {item.get('round')} | {item['model_version']} | {item.get('samples')} | "
                     f"{item.get('policy_failures')} | {_fmt(item.get('policy_failure_rate'), 2)} | "
                     f"{_fmt(metrics.get('false_alarm_rate_under_shift'), 2)} | {_fmt(metrics.get('miss_rate'), 2)} | "
                     f"{(item.get('uncertainty') or {}).get('escalated')} |")
    lines += ["", "## Agent decisions", ""]
    for decision in report["decisions"]:
        lines.append(f"- **Iteration {decision['iteration']}** ({decision['mode']}, evidence "
                     f"{decision['evidence']['sufficiency']}): {decision['summary']}")
        for selected in decision["selected"][:6]:
            lines.append(f"  - `{selected['cell']}` × {selected['samples']}: {selected['reason']}")
    hc = report["hard_cases"]
    lines += ["", "## Hard cases", "", f"Total: {hc['total']}. By category: {hc['by_category']}. "
              f"By environment: {hc['by_environment']}. By review status: {hc['by_status']}.", "",
              "## Retraining and regression", ""]
    for run in report["training_runs"]:
        lines.append(f"- Run `{run['run_id']}`: {run['status']} (parent `{run['parent_version']}`, candidate "
                     f"`{run['candidate_version']}`), cases {run['counts']}, approval {run['approval']}")
    for regression in report["regressions"]:
        lines.append(f"- Gate for `{regression['candidate']}` vs `{regression['baseline']}`: "
                     f"**{regression['status']}**")
        for check in regression["checks"] or []:
            lines.append(f"  - {check['name']}: {_fmt(check['baseline'])} → {_fmt(check['candidate'])} "
                         f"(Δ {_fmt(check['delta'])}, {check['kind']} {check['limit']}) "
                         f"{'✔' if check['passed'] else '✘'}")
    lines += ["", "## Conclusions", ""] + [f"- {text}" for text in report["conclusions"]]
    return "\n".join(lines) + "\n"


def save_campaign_report(ctx: AppContext, campaign_id: str) -> dict[str, Path]:
    report = campaign_report(ctx, campaign_id)
    directory = ctx.config.path("reports")
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"campaign_{campaign_id}.json"
    md_path = directory / f"campaign_{campaign_id}.md"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_path.write_text(campaign_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
