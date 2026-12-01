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

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.closed_loop import perception
from src.closed_loop.domains import PROJECT_ROOT, pools, relpath, source_group
from src.closed_loop.store import Store, sha256_file

MANIFEST_VERSION = "1.0"

# min_stressed_f1_gain: a candidate must beat the parent by a meaningful margin on the stressed held-out set;
# a tie or a +0.005 wobble is noise from a tiny fine-tune and must not replace the model.
GATE = {
    "max_clean_recall_drop": 0.02,
    "max_clean_precision_drop": 0.03,
    "min_stressed_f1_gain": 0.01,
    "max_stressed_precision_drop": 0.05,
    "max_stressed_recall_drop": 0.02,
}


def build_heldout(domain: str, run_id: str, conditions: list[str], band: tuple[float, float], size: int,
                  run_dir: Path, benchmark_id: str | None = None, pool_name: str = "heldout") -> list[dict]:
    """Fixed held-out images (never trained on) x clean + each selected condition.

    When ``benchmark_id`` is provided (e.g. ``'idd-v1'``), corruptions, severities, seeds,
    and output image hashes are identical across comparable runs. Also writes a versioned
    ``heldout_manifest.json`` under ``run_dir``.
    """
    seed_key = benchmark_id or run_id
    items = []
    for source in pools(domain)[pool_name][:size]:
        src_rel = relpath(source)
        src_sha = sha256_file(source)
        grp = source_group(domain, source)
        items.append({
            "item_id": f"{source.stem}|clean",
            "source_image": src_rel,
            "source_sha256": src_sha,
            "source_group": grp,
            "condition": None,
            "severity": 0.0,
            "seed": 0,
            "image_path": src_rel,
            "sha256": src_sha,
        })
        for condition in conditions:
            seed = perception.derive_seed(seed_key, "heldout", source.name, condition)
            severity = band[0] + (band[1] - band[0]) * ((seed % 1000) / 999)
            record = perception.render_stress(domain, source, condition, severity, seed,
                                              run_dir / "heldout" / f"{source.stem}_{condition}.png")
            items.append({
                "item_id": f"{source.stem}|{condition}",
                "source_sha256": src_sha,
                "source_group": grp,
                **record,
            })

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "domain": domain,
        "run_id": run_id,
        "benchmark_id": seed_key,
        "pool": pool_name,
        "conditions": list(conditions),
        "severity_band": list(band),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "items": items,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "heldout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return items


def verify_identical_eval_data(before_items: list[dict], after_items: list[dict]) -> list[str]:
    """Validate that parent and candidate models were evaluated on identical items and image hashes."""
    problems = []
    if len(before_items) != len(after_items):
        problems.append(f"evaluation item count mismatch: before={len(before_items)}, after={len(after_items)}")
        return problems
    for b, a in zip(before_items, after_items):
        b_item = b.get("item", b)
        a_item = a.get("item", a)
        for field in ("item_id", "source_image", "condition", "severity"):
            if b_item.get(field) != a_item.get(field):
                problems.append(f"evaluation mismatch on {field}: {b_item.get(field)!r} vs {a_item.get(field)!r}")
                return problems
        if b_item.get("sha256") and a_item.get("sha256") and b_item.get("sha256") != a_item.get("sha256"):
            problems.append(f"image hash mismatch on {b_item.get('item_id')}")
            return problems
    return problems


def evaluate_items(store: Store, version: str, domain: str, items: list[dict],
                   progress: Callable[[int, int], None] | None = None,
                   device: str | None = None,
                   conf: float = perception.CONF_THRESHOLD,
                   iou: float = perception.NMS_IOU_THRESHOLD) -> list[dict]:
    results, truth_cache = [], {}
    for index, item in enumerate(items, 1):
        source = item["source_image"]
        if source not in truth_cache:
            truth_cache[source] = perception.ground_truth(domain, PROJECT_ROOT / source)
        predictions = perception.predict(store, version, PROJECT_ROOT / item["image_path"],
                                         conf=conf, iou=iou, device=device)
        item_meta = {k: item[k] for k in ("item_id", "source_image", "condition", "severity") if k in item}
        if "sha256" in item:
            item_meta["sha256"] = item["sha256"]
        results.append({"item": item_meta,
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
         recovery: dict, limits: dict[str, float] | None = None,
         before_items: list[dict] | None = None, after_items: list[dict] | None = None) -> dict:
    """PASS / FAIL / INVALID. INVALID = the comparison itself cannot be trusted.

    Distinguishes legacy checks from the expanded reliability policy (which also enforces
    configurable stressed-precision and stressed-recall regression limits and reports
    condition-wise regressions).
    """
    cfg = {**GATE, **(limits or {})}
    problems = []
    if not stressed_before or not clean_before or not stressed_after or not clean_after:
        problems.append("missing before/after evaluation summary")
    if (stressed_before.get("objects") or 0) <= 0 or (clean_before.get("objects") or 0) <= 0:
        problems.append("held-out set has no ground-truth objects")
    if (stressed_after.get("objects") or 0) <= 0 or (clean_after.get("objects") or 0) <= 0:
        problems.append("candidate evaluation has no ground-truth objects")
    if stressed_before.get("objects") != stressed_after.get("objects") or clean_before.get("objects") != clean_after.get("objects"):
        problems.append("before/after ground-truth object counts do not match")
    if (recovery.get("totals") or {}).get("previously_failed", 0) == 0:
        problems.append("the parent model made no errors on the held-out set, so recovery is undefined")
    if any(m.get(k) is None for m in (stressed_before, stressed_after, clean_before, clean_after)
           for k in ("precision", "recall", "f1")):
        problems.append("a required metric (precision, recall, or f1) is undefined")
    if before_items is not None and after_items is not None:
        problems.extend(verify_identical_eval_data(before_items, after_items))

    if problems:
        return {
            "status": "INVALID",
            "legacy_status": "INVALID",
            "expanded_status": "INVALID",
            "checks": [],
            "legacy_checks": [],
            "expanded_checks": [],
            "condition_regressions": {},
            "reasons": problems,
        }

    def check(name: str, value: float, limit: float, passed: bool, text: str) -> dict:
        return {"name": name, "value": round(value, 4), "limit": limit, "passed": passed, "text": text}

    t = recovery["totals"]
    clean_recall_drop = clean_before["recall"] - clean_after["recall"]
    clean_precision_drop = clean_before["precision"] - clean_after["precision"]
    stressed_precision_drop = stressed_before["precision"] - stressed_after["precision"]
    stressed_recall_drop = stressed_before["recall"] - stressed_after["recall"]

    legacy_checks = [
        check("stressed_f1_gain", stressed_after["f1"] - stressed_before["f1"], cfg["min_stressed_f1_gain"],
              stressed_after["f1"] - stressed_before["f1"] >= cfg["min_stressed_f1_gain"],
              f"held-out stressed F1 {stressed_before['f1']:.3f} -> {stressed_after['f1']:.3f}"),
        check("recovered_exceeds_newly_broken", t["recovered"] - t["newly_broken"], 0,
              t["recovered"] > t["newly_broken"],
              f"recovered {t['recovered']} vs newly broken {t['newly_broken']} held-out cases (clean + stressed)"),
        check("clean_recall_drop", clean_recall_drop, cfg["max_clean_recall_drop"],
              clean_recall_drop <= cfg["max_clean_recall_drop"],
              f"clean held-out recall {clean_before['recall']:.3f} -> {clean_after['recall']:.3f}"),
        check("clean_precision_drop", clean_precision_drop, cfg["max_clean_precision_drop"],
              clean_precision_drop <= cfg["max_clean_precision_drop"],
              f"clean held-out precision {clean_before['precision']:.3f} -> {clean_after['precision']:.3f}"),
    ]
    expanded_only_checks = [
        check("stressed_precision_drop", stressed_precision_drop, cfg["max_stressed_precision_drop"],
              stressed_precision_drop <= cfg["max_stressed_precision_drop"],
              f"held-out stressed precision {stressed_before['precision']:.3f} -> {stressed_after['precision']:.3f}"),
        check("stressed_recall_drop", stressed_recall_drop, cfg["max_stressed_recall_drop"],
              stressed_recall_drop <= cfg["max_stressed_recall_drop"],
              f"held-out stressed recall {stressed_before['recall']:.3f} -> {stressed_after['recall']:.3f}"),
    ]

    cond_regressions: dict[str, dict[str, Any]] = {}
    before_conds = stressed_before.get("by_condition") or {}
    after_conds = stressed_after.get("by_condition") or {}
    for cond, bm in sorted(before_conds.items()):
        am = after_conds.get(cond)
        if not am:
            continue
        p_drop = (bm["precision"] - am["precision"]) if (bm.get("precision") is not None and am.get("precision") is not None) else None
        r_drop = (bm["recall"] - am["recall"]) if (bm.get("recall") is not None and am.get("recall") is not None) else None
        f1_delta = (am["f1"] - bm["f1"]) if (bm.get("f1") is not None and am.get("f1") is not None) else None
        regressed = bool(
            (p_drop is not None and p_drop > cfg["max_stressed_precision_drop"])
            or (r_drop is not None and r_drop > cfg["max_stressed_recall_drop"])
            or (f1_delta is not None and f1_delta < 0)
        )
        cond_regressions[cond] = {
            "precision_before": bm.get("precision"),
            "precision_after": am.get("precision"),
            "precision_drop": round(p_drop, 4) if p_drop is not None else None,
            "recall_before": bm.get("recall"),
            "recall_after": am.get("recall"),
            "recall_drop": round(r_drop, 4) if r_drop is not None else None,
            "f1_before": bm.get("f1"),
            "f1_after": am.get("f1"),
            "f1_delta": round(f1_delta, 4) if f1_delta is not None else None,
            "regressed": regressed,
        }

    all_checks = legacy_checks + expanded_only_checks
    legacy_failed = [c for c in legacy_checks if not c["passed"]]
    expanded_failed = [c for c in all_checks if not c["passed"]]
    legacy_status = "FAIL" if legacy_failed else "PASS"
    expanded_status = "FAIL" if expanded_failed else "PASS"

    return {
        "status": expanded_status,
        "legacy_status": legacy_status,
        "expanded_status": expanded_status,
        "checks": all_checks,
        "legacy_checks": legacy_checks,
        "expanded_checks": expanded_only_checks,
        "condition_regressions": cond_regressions,
        "reasons": [f"✗ {c['text']}" for c in expanded_failed] or ["all regression checks passed"],
    }
