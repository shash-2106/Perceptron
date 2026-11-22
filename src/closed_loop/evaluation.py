"""Held-out before/after evaluation, recovered-failure analysis and the regression gate.

Unit of analysis ("case"): one ground-truth object in one held-out image. The held-out set is
frozen (and scored with the parent model) *before* any training happens; the candidate is then
scored on exactly the same items, so every "before" has an "after".

    Previously failed cases recovered (%) = recovered / previously failed x 100
      previously failed = cases the parent model did not predict correctly
      recovered          = of those, cases the updated model now predicts correctly
      newly broken       = cases the parent got right but the updated model gets wrong (reported too)
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable

from src.closed_loop import perception
from src.closed_loop.domains import PROJECT_ROOT, pools, relpath
from src.closed_loop.store import Store

# min_stressed_f1_gain: a candidate must beat the parent by a meaningful margin on the stressed held-out set;
# a tie or a +0.005 wobble is noise from a tiny fine-tune and must not replace the model.
GATE = {"max_clean_recall_drop": 0.02, "max_clean_precision_drop": 0.03, "min_stressed_f1_gain": 0.01}


def build_heldout(domain: str, run_id: str, conditions: list[str], band: tuple[float, float], size: int,
                  run_dir: Path) -> list[dict]:
    """Fixed held-out images (never trained on) x clean + each selected condition."""
    items = []
    for source in pools(domain)["heldout"][:size]:
        items.append({"item_id": f"{source.stem}|clean", "source_image": relpath(source), "condition": None,
                      "severity": 0.0, "seed": 0, "image_path": relpath(source)})
        for condition in conditions:
            seed = perception.derive_seed(run_id, "heldout", source.name, condition)
            severity = band[0] + (band[1] - band[0]) * ((seed % 1000) / 999)
            record = perception.render_stress(domain, source, condition, severity, seed,
                                              run_dir / "heldout" / f"{source.stem}_{condition}.png")
            items.append({"item_id": f"{source.stem}|{condition}", **record})
    return items


def evaluate_items(store: Store, version: str, domain: str, items: list[dict],
                   progress: Callable[[int, int], None] | None = None) -> list[dict]:
    results, truth_cache = [], {}
    for index, item in enumerate(items, 1):
        source = item["source_image"]
        if source not in truth_cache:
            truth_cache[source] = perception.ground_truth(domain, PROJECT_ROOT / source)
        predictions = perception.predict(store, version, PROJECT_ROOT / item["image_path"])
        results.append({"item": {k: item[k] for k in ("item_id", "source_image", "condition", "severity")},
                        "score": perception.score(predictions, truth_cache[source]),
                        "n_predictions": len(predictions)})
        if progress and (index % 8 == 0 or index == len(items)):
            progress(index, len(items))
    return results


def split_sets(results: list[dict]) -> tuple[list[dict], list[dict]]:
    stressed = [r for r in results if r["item"]["condition"]]
    clean = [r for r in results if not r["item"]["condition"]]
    return stressed, clean


def compare(before: list[dict], after: list[dict]) -> dict:
    after_by_item = {r["item"]["item_id"]: r for r in after}
    totals = defaultdict(int)
    by_class: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_condition: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    examples = []
    for b in before:
        a = after_by_item[b["item"]["item_id"]]
        for ob, oa in zip(b["score"]["objects"], a["score"]["objects"]):
            was, now = ob["status"] == "correct", oa["status"] == "correct"
            kind = ("recovered" if not was and now else "remaining" if not was else
                    "newly_broken" if not now else "kept")
            for bucket in (totals, by_class[ob["class_name"]], by_condition[b["item"]["condition"] or "clean"]):
                bucket["cases"] += 1
                bucket["previously_failed"] += not was
                bucket[kind] += 1
            if kind in ("recovered", "remaining", "newly_broken") and len(examples) < 400:
                examples.append({"item_id": b["item"]["item_id"], "gt_index": ob["gt_index"],
                                 "class_name": ob["class_name"], "condition": b["item"]["condition"],
                                 "before": ob["status"], "after": oa["status"], "kind": kind})

    def finish(d: dict) -> dict:
        out = {k: int(d.get(k, 0)) for k in ("cases", "previously_failed", "recovered", "remaining",
                                              "newly_broken", "kept")}
        out["recovered_pct"] = 100 * out["recovered"] / out["previously_failed"] if out["previously_failed"] else None
        return out

    return {"totals": finish(totals), "by_class": {k: finish(v) for k, v in sorted(by_class.items())},
            "by_condition": {k: finish(v) for k, v in sorted(by_condition.items())}, "examples": examples}


def gate(stressed_before: dict, stressed_after: dict, clean_before: dict, clean_after: dict,
         recovery: dict) -> dict:
    """PASS / FAIL / INVALID. INVALID = the comparison itself cannot be trusted."""
    problems = []
    if not stressed_before.get("objects") or not clean_before.get("objects"):
        problems.append("held-out set has no ground-truth objects")
    if recovery["totals"]["previously_failed"] == 0:
        problems.append("the parent model made no errors on the held-out set, so recovery is undefined")
    if any(m.get(k) is None for m in (stressed_before, stressed_after, clean_before, clean_after)
           for k in ("recall", "f1")):
        problems.append("a required metric is undefined")
    if problems:
        return {"status": "INVALID", "checks": [], "reasons": problems}

    def check(name: str, value: float, limit: float, passed: bool, text: str) -> dict:
        return {"name": name, "value": round(value, 4), "limit": limit, "passed": passed, "text": text}

    t = recovery["totals"]
    recall_drop = clean_before["recall"] - clean_after["recall"]
    precision_drop = (clean_before["precision"] or 0) - (clean_after["precision"] or 0)
    checks = [
        check("stressed_f1_gain", stressed_after["f1"] - stressed_before["f1"], GATE["min_stressed_f1_gain"],
              stressed_after["f1"] - stressed_before["f1"] >= GATE["min_stressed_f1_gain"],
              f"held-out stressed F1 {stressed_before['f1']:.3f} -> {stressed_after['f1']:.3f}"),
        check("recovered_exceeds_newly_broken", t["recovered"] - t["newly_broken"], 0,
              t["recovered"] > t["newly_broken"],
              f"recovered {t['recovered']} vs newly broken {t['newly_broken']} held-out cases (clean + stressed)"),
        check("clean_recall_drop", recall_drop, GATE["max_clean_recall_drop"],
              recall_drop <= GATE["max_clean_recall_drop"],
              f"clean held-out recall {clean_before['recall']:.3f} -> {clean_after['recall']:.3f}"),
        check("clean_precision_drop", precision_drop, GATE["max_clean_precision_drop"],
              precision_drop <= GATE["max_clean_precision_drop"],
              f"clean held-out precision {(clean_before['precision'] or 0):.3f} -> "
              f"{(clean_after['precision'] or 0):.3f}"),
    ]
    failed = [c for c in checks if not c["passed"]]
    return {"status": "FAIL" if failed else "PASS", "checks": checks,
            "reasons": [f"✗ {c['text']}" for c in failed] or ["all regression checks passed"]}
