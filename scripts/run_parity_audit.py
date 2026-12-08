#!/usr/bin/env python3
"""Parity & Multi-Generation Audit Runner (isolated scratch DBs; never mutates production DB)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from langgraph.types import Command

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_phase2 import _checkpoint_delta
from src.closed_loop import evaluation, graph as graph_mod, perception, runner, store as store_mod, training
from src.closed_loop.domains import get_domain, label_classes, pools, relpath, source_group, split_images
from src.closed_loop.store import Store

AUDIT_ROOT = PROJECT_ROOT / "experiments" / "phase4" / "parity_audit"


def run_controlled_repro(device: str = "mps") -> dict:
    """Task 3: Controlled reproduction of IDD-P4-KD50 through the actual LangGraph retrain/eval/register nodes."""
    root = AUDIT_ROOT / "repro"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    orig_store_root = store_mod.ROOT
    orig_graph_root = graph_mod.ROOT
    store_mod.ROOT = root
    graph_mod.ROOT = root
    try:
        store = Store(root / "scratch.db")
        store.ensure_base_model("idd")
        run_id = "idd-repro-kd50"
        dom = get_domain("idd")
        cfg = {**dom.defaults, "seed": 42, "device": device, "benchmark_id": "phase2-idd-v1"}
        img = relpath(pools("idd")["probe"][0])
        store.create_run(run_id, "idd", img, cfg, "idd-base")

        # Load exact IDD-P4-KD50 hard cases & replay & manifest
        kd50_ds = PROJECT_ROOT / "experiments/phase4/runs/IDD-P4-KD50/dataset"
        cases_all = json.loads((PROJECT_ROOT / "experiments/phase4/mined_hard_cases_100.json").read_text())[:50]
        replay_stems = {p.name.replace("replay_", "") for p in (kd50_ds / "images/train").glob("replay_*")}
        replay_paths = [p for p in split_images("idd", "train") if p.name in replay_stems]
        cal_val = list(pools("idd")["calibration"][:12])
        rdir = root / "runs" / run_id
        ds_info = training.write_dataset("idd", rdir / "dataset", cases_all, replay_paths, val_images=cal_val)

        items = json.loads((PROJECT_ROOT / "experiments/phase2/manifests/phase2-idd-v1.json").read_text())["items"]
        # Copy manifest images into rdir/heldout if needed or point directly to manifest items
        store.save_heldout(run_id, "idd", items)
        b_res = evaluation.evaluate_items(store, "idd-base", "idd", items, device=device)
        b_s, b_c = evaluation.split_sets(b_res)
        before = {"stressed": perception.aggregate(b_s), "clean": perception.aggregate(b_c)}
        store.add_evaluation(run_id, "idd", "idd-base", "heldout", before, b_res)

        g = graph_mod.build_graph(store)
        fns = {n: g.nodes[n].runnable for n in ("retrain", "regression_evaluation", "register_model")}
        state = {
            "run_id": run_id,
            "domain": "idd",
            "image": img,
            "config": cfg,
            "parent_model": "idd-base",
            "dataset": {"hard_cases": ds_info["hard_cases"], "replay": ds_info["replay"],
                        "total": ds_info["total"], "config": relpath(ds_info["config"])},
            "before": before,
        }
        state.update(fns["retrain"].invoke(state))
        state.update(fns["regression_evaluation"].invoke(state))
        state.update(fns["register_model"].invoke(state))

        kd50_ref = json.loads((PROJECT_ROOT / "experiments/phase4/metrics/IDD-P4-KD50.json").read_text())
        cand_path = PROJECT_ROOT / store.get_model(state["candidate_model"])["path"]
        ref_path = PROJECT_ROOT / kd50_ref["checkpoint_path"]
        out = {
            "kind": "controlled_reproduction",
            "run_id": run_id,
            "repro_clean_f1": round(state["after"]["clean"]["f1"], 4),
            "repro_stressed_f1": round(state["after"]["stressed"]["f1"], 4),
            "repro_gate": state["gate"]["status"],
            "ref_clean_f1": round(kd50_ref["fixed_eval"]["clean"]["f1"], 4),
            "ref_stressed_f1": round(kd50_ref["fixed_eval"]["stressed"]["f1"], 4),
            "ref_gate": kd50_ref["gate"]["status"],
            "checkpoint_delta_vs_ref": _checkpoint_delta(ref_path, cand_path),
            "train_telemetry": state.get("train_telemetry"),
        }
        (AUDIT_ROOT / "repro_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("REPRO:", json.dumps(out, indent=2))
        return out
    finally:
        store_mod.ROOT = orig_store_root
        graph_mod.ROOT = orig_graph_root


def run_autonomous(device: str = "mps") -> dict:
    """Task 4: Autonomous LangGraph run from idd-base with parity-fixed graph.py."""
    root = AUDIT_ROOT / "autonomous"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    orig_store_root = store_mod.ROOT
    orig_graph_root = graph_mod.ROOT
    store_mod.ROOT = root
    graph_mod.ROOT = root
    try:
        store = Store(root / "scratch.db")
        store.ensure_base_model("idd")
        probe_imgs = [p for p in pools("idd")["probe"] if perception.ground_truth("idd", p)]
        img = relpath(probe_imgs[0])
        run_id = runner.create_run(store, "idd", img, {
            "device": device, "benchmark_id": "phase2-idd-v1", "seed": 42,
        })
        with graph_mod.compiled(store) as g:
            state = {"run_id": run_id, "domain": "idd", "image": img,
                     "config": store.get_run(run_id)["config"], "parent_model": "idd-base"}
            res1 = g.invoke(state, runner.thread(run_id))
            assert "__interrupt__" in res1
            g.invoke(Command(resume={"approved": True, "reviewer": "parity-audit", "rejected_case_ids": []}),
                     runner.thread(run_id))
        r = store.get_run(run_id)
        s = r["summary"]
        out = {
            "kind": "autonomous_from_idd_base",
            "run_id": run_id,
            "status": r["status"],
            "n_generated": s.get("n_generated"),
            "n_verified": s.get("n_verified"),
            "dataset": s.get("dataset"),
            "before_clean_f1": round(s["before"]["clean"]["f1"], 4),
            "before_stressed_f1": round(s["before"]["stressed"]["f1"], 4),
            "after_clean_f1": round(s["after"]["clean"]["f1"], 4),
            "after_stressed_f1": round(s["after"]["stressed"]["f1"], 4),
            "recovery": s["recovery"]["all"]["totals"],
            "gate": s["gate"],
        }
        (AUDIT_ROOT / "autonomous_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("AUTONOMOUS:", json.dumps(out, indent=2))
        return out
    finally:
        store_mod.ROOT = orig_store_root
        graph_mod.ROOT = orig_graph_root


def run_multigen(device: str = "mps") -> dict:
    """Task 5: Multi-generation continual learning from idd-p4-kd50 with persistent prior hard-case replay."""
    root = AUDIT_ROOT / "multigen"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    orig_store_root = store_mod.ROOT
    orig_graph_root = graph_mod.ROOT
    store_mod.ROOT = root
    graph_mod.ROOT = root
    try:
        store = Store(root / "scratch.db")
        store.ensure_base_model("idd")
        kd50_ckpt = PROJECT_ROOT / "experiments/phase4/runs/IDD-P4-KD50/train/weights/last.pt"
        store.register_model("idd-p4-kd50", "idd", kd50_ckpt, "idd-base", "IDD-P4-KD50", "promoted")
        store.promote("idd-p4-kd50")
        # Seed prior-gen approved hard cases from IDD-P4-KD50
        for c in json.loads((PROJECT_ROOT / "experiments/phase4/mined_hard_cases_100.json").read_text())[:50]:
            store.add_hard_case({
                "case_id": c["case_id"], "run_id": "IDD-P4-KD50", "domain": "idd", "origin": c["origin"],
                "source_image": c["source_image"], "condition": c["condition"], "severity": c["severity"],
                "seed": c["seed"], "image_path": c["image_path"], "sha256": c["sha256"],
                "status": "verified", "approval": "approved", "failure_types": ["missed_detection"],
                "n_objects": 1, "n_failed": 1, "ground_truth": [], "pred_before": {},
                "pred_after": None, "model_before": "idd-base", "model_after": "idd-p4-kd50",
                "reviewer": "phase4", "created_at": "2026-12-01T17:20:00+00:00",
            })

        probe_imgs = [p for p in pools("idd")["probe"] if perception.ground_truth("idd", p)]
        img = relpath(probe_imgs[0])
        run_id = runner.create_run(store, "idd", img, {
            "device": device, "benchmark_id": "phase2-idd-v1", "seed": 42,
            "multigen_replay_fraction": 0.25,
        })
        with graph_mod.compiled(store) as g:
            state = {"run_id": run_id, "domain": "idd", "image": img,
                     "config": store.get_run(run_id)["config"], "parent_model": "idd-p4-kd50"}
            res1 = g.invoke(state, runner.thread(run_id))
            assert "__interrupt__" in res1
            g.invoke(Command(resume={"approved": True, "reviewer": "multigen-audit", "rejected_case_ids": []}),
                     runner.thread(run_id))
        r = store.get_run(run_id)
        s = r["summary"]
        out = {
            "kind": "multigen_from_idd_p4_kd50",
            "run_id": run_id,
            "status": r["status"],
            "dataset": s.get("dataset"),
            "before_clean_f1": round(s["before"]["clean"]["f1"], 4),
            "before_stressed_f1": round(s["before"]["stressed"]["f1"], 4),
            "after_clean_f1": round(s["after"]["clean"]["f1"], 4),
            "after_stressed_f1": round(s["after"]["stressed"]["f1"], 4),
            "recovery": s["recovery"]["all"]["totals"],
            "gate": s["gate"],
        }
        (AUDIT_ROOT / "multigen_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("MULTIGEN:", json.dumps(out, indent=2))
        return out
    finally:
        store_mod.ROOT = orig_store_root
        graph_mod.ROOT = orig_graph_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["repro", "autonomous", "multigen", "all"])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.mode in ("repro", "all"):
        run_controlled_repro(args.device)
    if args.mode in ("autonomous", "all"):
        run_autonomous(args.device)
    if args.mode in ("multigen", "all"):
        run_multigen(args.device)
