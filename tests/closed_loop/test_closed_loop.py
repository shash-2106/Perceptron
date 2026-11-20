"""Tests for the closed-loop learning package (src/closed_loop).

Unit tests run in seconds. ``test_full_loop_*`` executes the real LangGraph end to end
(real YOLO inference and a 1-epoch fine-tune) in an isolated store under
artifacts/closed_loop_test/, approving only its own throwaway batch; it never touches
the real database or real runs.
"""
from __future__ import annotations

import shutil
import uuid

import pytest
from langgraph.types import Command

from src.closed_loop import evaluation, perception
from src.closed_loop.domains import PROJECT_ROOT, get_domain, pools, relpath

pytestmark = pytest.mark.skipif(not get_domain("pcb").available()[0], reason="DeepPCB / PCB checkpoint missing")


# --------------------------------------------------------------------------- unit


def test_pools_are_disjoint_deterministic_and_from_val():
    for domain in ("idd", "pcb"):
        if not get_domain(domain).available()[0]:
            continue
        p = pools(domain)
        assert set(p["heldout"]).isdisjoint(p["probe"])
        assert all("/images/val/" in path.as_posix() for path in p["heldout"] + p["probe"])
        pools.cache_clear()
        assert pools(domain)["heldout"] == p["heldout"]


def test_score_classifies_objects():
    truth = [{"class_id": 0, "class_name": "a", "bbox_xyxy": [0, 0, 10, 10]},
             {"class_id": 1, "class_name": "b", "bbox_xyxy": [20, 20, 30, 30]},
             {"class_id": 0, "class_name": "a", "bbox_xyxy": [50, 50, 60, 60]}]
    preds = [{"class_id": 0, "class_name": "a", "confidence": .9, "bbox_xyxy": [0, 0, 10, 10]},
             {"class_id": 0, "class_name": "a", "confidence": .8, "bbox_xyxy": [20, 20, 30, 30]},
             {"class_id": 1, "class_name": "b", "confidence": .7, "bbox_xyxy": [80, 80, 90, 90]}]
    result = perception.score(preds, truth)
    assert [o["status"] for o in result["objects"]] == ["correct", "wrong_class", "missed_detection"]
    assert (result["tp"], result["fn"], result["fp"]) == (1, 2, 2)


def _results(statuses):
    return [{"item": {"item_id": f"i{i}", "condition": "fog"},
             "score": {"objects": [{"gt_index": 0, "class_name": "car", "status": s}]}} for i, s in enumerate(statuses)]


def test_compare_counts_recovered_and_newly_broken():
    before = _results(["missed_detection", "missed_detection", "correct", "wrong_class"])
    after = _results(["correct", "missed_detection", "missed_detection", "correct"])
    t = evaluation.compare(before, after)["totals"]
    assert (t["previously_failed"], t["recovered"], t["remaining"], t["newly_broken"]) == (3, 2, 1, 1)
    assert t["recovered_pct"] == pytest.approx(200 / 3)


def test_gate_pass_fail_invalid():
    good = {"objects": 10, "recall": .5, "precision": .8, "f1": .6}
    better = {"objects": 10, "recall": .7, "precision": .8, "f1": .75}
    recovery = {"totals": {"previously_failed": 5, "recovered": 3, "newly_broken": 0}}
    assert evaluation.gate(good, better, good, good, recovery)["status"] == "PASS"
    clean_worse = {**good, "recall": .4}
    assert evaluation.gate(good, better, good, clean_worse, recovery)["status"] == "FAIL"
    none_failed = {"totals": {"previously_failed": 0, "recovered": 0, "newly_broken": 0}}
    assert evaluation.gate(good, better, good, good, none_failed)["status"] == "INVALID"


def test_render_is_deterministic_and_label_preserving(tmp_path):
    source = pools("pcb")["probe"][0]
    out = PROJECT_ROOT / "artifacts" / "closed_loop_test" / f"render-{uuid.uuid4().hex[:6]}"
    try:
        a = perception.render_stress("pcb", source, "reflections", 0.737, 11, out / "a.png")
        b = perception.render_stress("pcb", source, "reflections", 0.737, 11, out / "b.png")
        c = perception.render_stress("pcb", source, "reflections", 0.737, 12, out / "c.png")
        assert a["sha256"] == b["sha256"] != c["sha256"]
        assert perception.verify_render("pcb", a, out / "check.png")
        import cv2
        assert cv2.imread(str(PROJECT_ROOT / a["image_path"])).shape == cv2.imread(str(source)).shape
    finally:
        shutil.rmtree(out, ignore_errors=True)


# --------------------------------------------------------------------------- integration


@pytest.fixture()
def isolated(monkeypatch):
    from src.closed_loop import graph as graph_module
    from src.closed_loop import store as store_module
    root = PROJECT_ROOT / "artifacts" / "closed_loop_test" / uuid.uuid4().hex[:8]
    monkeypatch.setattr(store_module, "ROOT", root)
    monkeypatch.setattr(graph_module, "ROOT", root)
    store = store_module.Store(root / "perceptron.db")
    yield store, root
    shutil.rmtree(root, ignore_errors=True)


def test_create_run_rejects_heldout_image(isolated):
    from src.closed_loop import runner
    store, _ = isolated
    with pytest.raises(ValueError, match="probe pool"):
        runner.create_run(store, "pcb", relpath(pools("pcb")["heldout"][0]))


def test_full_loop_pcb_approval_retrain_gate(isolated):
    from src.closed_loop import runner
    from src.closed_loop.graph import compiled
    store, _ = isolated
    image = relpath(pools("pcb")["probe"][0])
    run_id = runner.create_run(store, "pcb", image, {"related_images": 2, "variant_seeds": 1, "heldout_size": 3,
                                                     "epochs": 1, "batch": 4})
    with compiled(store) as graph:
        state = {"run_id": run_id, "domain": "pcb", "image": image, "config": store.get_run(run_id)["config"],
                 "parent_model": "pcb-base"}
        result = graph.invoke(state, runner.thread(run_id))
        assert "__interrupt__" in result, "the run must stop at the human approval gate"
        assert store.get_run(run_id)["status"] == "awaiting_approval"
        assert store.models("pcb") and all(m["status"] == "base" for m in store.models("pcb")), \
            "no model may be trained before approval"
        cases = store.hard_cases(run_id=run_id)
        assert cases and all(c["approval"] == "pending" for c in cases)
        heldout_sources = {i["source_image"] for i in store.heldout(run_id)}
        assert heldout_sources.isdisjoint({c["source_image"] for c in cases})
        rejected = [cases[0]["case_id"]] if len(cases) > 1 else []
        graph.invoke(Command(resume={"approved": True, "reviewer": "pytest", "rejected_case_ids": rejected}),
                     runner.thread(run_id))

    run = store.get_run(run_id)
    summary = run["summary"]
    assert run["status"] == "completed", run["error"]
    assert summary.get("dataset"), f"no training happened: {summary.get('skip_reason')}"
    approvals = {c["case_id"]: c["approval"] for c in store.hard_cases(run_id=run_id)}
    assert all(approvals[c] == "rejected" for c in rejected)
    assert summary["dataset"]["leakage_check"] == "passed"
    assert summary["dataset"]["hard_cases"] == len(cases) - len(rejected)
    assert summary["gate"]["status"] in ("PASS", "FAIL", "INVALID")
    totals = summary["recovery"]["all"]["totals"]
    assert totals["recovered"] + totals["remaining"] == totals["previously_failed"]
    candidate = store.get_model(run["candidate_model"])
    assert candidate["parent"] == "pcb-base"
    assert (summary["gate"]["status"] == "PASS") == bool(candidate["is_current"])
    kinds = [e["kind"] for e in store.events(run_id)]
    started = [e["stage"] for e in store.events(run_id) if e["kind"] == "stage_started"]
    assert "approval_requested" in kinds and "epoch" in kinds
    assert started[0] == "load_inputs" and started[-1] == "report"
    assert started.index("freeze_heldout") < started.index("retrain") < started.index("regression_evaluation")
