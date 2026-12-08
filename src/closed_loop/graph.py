"""The Perceptron closed-loop LangGraph for one selected image.

load → initial inference → failure identification → observation-condition analysis →
adaptive stress selection → hard-case generation → evaluation → failure verification →
hard-case storage → held-out freeze + baseline → HUMAN APPROVAL (interrupt) → dataset
preparation → controlled retraining → regression evaluation → model registration → report.

Every node emits ``stage_started`` / ``stage_completed`` events (with a message built from the
node's actual results) into SQLite; the website animates the architecture from those events.
State is checkpointed (SqliteSaver), so a run pauses at the approval gate and resumes later.
"""
from __future__ import annotations

import json
import random
import shutil
import sqlite3
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.closed_loop import continual, evaluation, perception, training
from src.closed_loop.domains import PROJECT_ROOT, get_domain, label_classes, pools, relpath, source_group, split_images
from src.closed_loop.store import ROOT, Store, now

PROBE_SEVERITIES = (0.35, 0.65, 0.95)

STAGES: list[tuple[str, str, str]] = [
    ("load_inputs", "Load image & model", "Read the selected image, its human annotations and the current model"),
    ("initial_inference", "Initial inference", "Run the current detector on the original image"),
    ("identify_failures", "Failure identification", "Compare predictions with ground truth object by object"),
    ("analyze_conditions", "Observation analysis", "Probe each observation condition at three severities"),
    ("select_stress_conditions", "Adaptive stress selection", "Rank conditions by measured degradation"),
    ("generate_hard_cases", "Hard-case generation", "Render the selected conditions on this image and related images"),
    ("evaluate_generated", "Evaluate generated images", "Run the detector on every generated image"),
    ("verify_failures", "Failure verification", "Keep reproducible, label-valid failures only"),
    ("store_hard_cases", "Hard-case storage", "Persist verified hard cases with provenance"),
    ("freeze_heldout", "Held-out baseline", "Freeze an unseen evaluation set and score the current model"),
    ("human_approval", "Human approval", "A reviewer approves or rejects the training batch"),
    ("prepare_dataset", "Dataset preparation", "Approved hard cases + replay, leakage check"),
    ("retrain", "Controlled retraining", "Fine-tune the current model"),
    ("regression_evaluation", "Regression evaluation", "Score the updated model on the same held-out set"),
    ("register_model", "Model registration", "Promote on PASS, keep the current model otherwise"),
    ("report", "Report", "Summarise the run"),
]
LABELS = {name: label for name, label, _ in STAGES}


class LoopState(TypedDict, total=False):
    run_id: str
    domain: str
    image: str
    config: dict
    parent_model: str
    clean: dict
    probe: list
    selection: dict
    generated_file: str
    n_generated: int
    n_failing: int
    n_verified: int
    heldout_file: str
    before: dict
    approval: dict
    dataset: dict
    train_telemetry: dict
    candidate_model: str
    after: dict
    gate: dict
    recovery: dict
    skip_reason: str
    failed: bool
    error: str


def run_dir(run_id: str) -> Path:
    return ROOT / "runs" / run_id


def url(rel: str) -> str:
    return f"/files/{rel}"


def describe_counts(objects: list[dict]) -> str:
    counts: dict[str, int] = {}
    for o in objects:
        counts[o["class_name"]] = counts.get(o["class_name"], 0) + 1
    return ", ".join(f"{n}×{k}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1])) or "none"


def build_graph(store: Store):
    def stage(name: str, fn: Callable[[LoopState], tuple[dict, str, dict]]):
        def node(state: LoopState) -> dict:
            run_id = state["run_id"]
            store.update_run(run_id, stage=name)
            store.add_event(run_id, "stage_started", name, dict((s, d) for s, _, d in STAGES)[name])
            try:
                updates, message, payload = fn(state)
            except GraphBubbleUp:
                raise
            except Exception as exc:  # recorded, then routed to the report node
                store.add_event(run_id, "stage_failed", name, f"{type(exc).__name__}: {exc}",
                                {"traceback": traceback.format_exc()[-2000:]})
                return {"failed": True, "error": f"{LABELS[name]}: {type(exc).__name__}: {exc}"}
            store.add_event(run_id, "stage_completed", name, message, payload)
            return updates
        node.__name__ = name
        return node

    def progress(run_id: str, name: str, what: str) -> Callable[[int, int], None]:
        return lambda done, total: store.add_event(run_id, "progress", name, f"{what}: {done}/{total}",
                                                   {"done": done, "total": total})

    # ------------------------------------------------------------------ nodes
    def load_inputs(state: LoopState):
        dom = get_domain(state["domain"])
        ok, reason = dom.available()
        if not ok:
            raise RuntimeError(f"{dom.title} is unavailable: {reason}")
        image = PROJECT_ROOT / state["image"]
        if image not in pools(state["domain"])["probe"]:
            raise ValueError("The selected image is not in the probe pool (held-out images cannot be selected)")
        truth = perception.ground_truth(state["domain"], image)
        if not truth:
            raise ValueError("The selected image has no annotated objects")
        model = store.get_model(state["parent_model"])
        return ({}, f"Loaded {image.name} with {len(truth)} annotated {dom.object_word}s ({describe_counts(truth)}). "
                    f"Model under test: {model['version']} (SHA-256 {model['sha256'][:12]}…).",
                {"image": url(state["image"]), "ground_truth": truth, "model": model["version"]})

    def initial_inference(state: LoopState):
        device = (state.get("config") or {}).get("device")
        image = PROJECT_ROOT / state["image"]
        predictions = perception.predict(store, state["parent_model"], image, device=device)
        truth = perception.ground_truth(state["domain"], image)
        result = perception.score(predictions, truth)
        clean = {"predictions": predictions, "score": result, **perception.prf(result["tp"], result["fp"], result["fn"])}
        return ({"clean": clean},
                f"{len(predictions)} predictions at confidence ≥ {perception.CONF_THRESHOLD}; "
                f"{result['tp']} of {len(truth)} annotated objects correctly detected.",
                {"image": url(state["image"]), "predictions": predictions, "ground_truth": truth,
                 "objects": result["objects"]})

    def identify_failures(state: LoopState):
        objects = state["clean"]["score"]["objects"]
        failed = [o for o in objects if o["status"] != "correct"]
        text = ", ".join(f"{o['status'].replace('_', ' ')} ({o['class_name']})" for o in failed[:8])
        message = (f"Original image: {len(failed)} of {len(objects)} objects not predicted correctly"
                   + (f": {text}" if failed else " — the model handles the clean image") +
                   f"; {state['clean']['score']['fp']} unmatched predictions.")
        return {}, message, {"failures": failed, "false_positives": state["clean"]["score"]["fp"]}

    def analyze_conditions(state: LoopState):
        dom = get_domain(state["domain"])
        device = (state.get("config") or {}).get("device")
        image = PROJECT_ROOT / state["image"]
        truth = perception.ground_truth(state["domain"], image)
        rows = []
        conditions = dom.trainable_conditions
        total = len(conditions) * len(PROBE_SEVERITIES)
        for condition in conditions:
            for severity in PROBE_SEVERITIES:
                seed = perception.derive_seed(state["run_id"], "probe", condition, severity)
                record = perception.render_stress(state["domain"], image, condition, severity, seed,
                                                  run_dir(state["run_id"]) / "probe" / f"{condition}_{severity}.png")
                result = perception.score(perception.predict(store, state["parent_model"],
                                                             PROJECT_ROOT / record["image_path"], device=device), truth)
                rows.append({"condition": condition, "label": dom.condition(condition).label, "severity": severity,
                             "correct": result["tp"], "objects": len(truth), "recall": result["tp"] / len(truth),
                             "false_positives": result["fp"], "image": url(record["image_path"])})
                progress(state["run_id"], "analyze_conditions", "probe images scored")(len(rows), total)
        worst = min(rows, key=lambda r: (r["recall"], -r["false_positives"]))
        return ({"probe": rows},
                f"Probed {len(conditions)} conditions × {len(PROBE_SEVERITIES)} severities. Clean recall "
                f"{state['clean']['recall']:.2f}; worst: {worst['label']} at {worst['severity']} → recall "
                f"{worst['recall']:.2f}.", {"rows": rows})

    def select_stress_conditions(state: LoopState):
        config = state["config"]
        r0 = state["clean"]["recall"]
        fp0 = state["clean"]["score"]["fp"]
        ranked = []
        for condition in get_domain(state["domain"]).trainable_conditions:
            rows = [r for r in state["probe"] if r["condition"] == condition]
            degradation = sum(max(0.0, r0 - r["recall"]) for r in rows) / len(rows)
            failure_rate = sum(1 - r["recall"] for r in rows) / len(rows)
            onset = next((r["severity"] for r in rows if r["recall"] < r0 or r["false_positives"] > fp0 + 1), None)
            ranked.append({"condition": condition, "label": rows[0]["label"], "degradation": round(degradation, 4),
                           "failure_rate": round(failure_rate, 4), "onset": onset,
                           "score": round(degradation + 0.25 * failure_rate, 4)})
        ranked.sort(key=lambda r: (-r["score"], r["condition"]))
        degrading = [r for r in ranked if r["onset"] is not None]
        if degrading:
            chosen, strategy = degrading[:config["max_conditions"]], "exploit"
            low = max(0.1, min(r["onset"] for r in chosen) - 0.1)
        else:
            chosen, strategy, low = ranked[:1], "explore", 0.6
        band = (round(low, 2), 1.0)
        for r in ranked:
            r["selected"] = r in chosen
            r["reason"] = (f"recall drops from {r0:.2f} (mean drop {r['degradation']:.2f}), failures start at "
                           f"severity {r['onset']}" if r["onset"] is not None else
                           "no measurable degradation on this image")
        selection = {"conditions": [r["condition"] for r in chosen], "band": band, "strategy": strategy,
                     "ranking": ranked}
        names = " and ".join(r["label"] for r in chosen)
        message = (f"{'Exploit' if strategy == 'exploit' else 'Explore'}: selected {names}, severity "
                   f"{band[0]:.2f}–{band[1]:.2f}. " + ("; ".join(f"{r['label']}: {r['reason']}" for r in chosen)))
        return {"selection": selection}, message, selection

    def generate_hard_cases(state: LoopState):
        config, sel = state["config"], state["selection"]
        image = PROJECT_ROOT / state["image"]
        out = run_dir(state["run_id"]) / "generated"
        low, high = sel["band"]
        train_high = min(0.85, high) if config.get("sequence_diverse") else high
        severities = [round(low + (train_high - low) * i / 2, 3) for i in range(3)]
        records = []
        for condition in sel["conditions"]:
            for severity in severities:
                for variant in range(config["variant_seeds"]):
                    seed = perception.derive_seed(state["run_id"], "selected", condition, severity, variant)
                    r = perception.render_stress(state["domain"], image, condition, severity, seed,
                                                 out / f"sel_{condition}_{severity}_{variant}.png")
                    records.append({**r, "origin": "selected"})
        target = label_classes(state["domain"], image)
        heldout = set(pools(state["domain"])["heldout"])
        rng = random.Random(perception.derive_seed(state["run_id"], "related"))
        candidates = [p for p in split_images(state["domain"], "train") if p not in heldout]
        rng.shuffle(candidates)
        candidates.sort(key=lambda p: -len(target & label_classes(state["domain"], p)) /
                        max(1, len(target | label_classes(state["domain"], p))))
        if config.get("sequence_diverse"):
            by_seq: dict[str, list[Path]] = {}
            for p in candidates:
                by_seq.setdefault(source_group(state["domain"], p), []).append(p)
            diverse, seqs, idx = [], list(by_seq.keys()), 0
            while len(diverse) < config["related_images"]:
                added = False
                for s in seqs:
                    if idx < len(by_seq[s]):
                        diverse.append(by_seq[s][idx])
                        added = True
                        if len(diverse) >= config["related_images"]:
                            break
                if not added:
                    break
                idx += 1
            related = diverse
        else:
            related = candidates[:config["related_images"]]
        related_sources = related
        for idx_src, source in enumerate(related_sources):
            conds = [sel["conditions"][idx_src % len(sel["conditions"])]] if config.get("sequence_diverse") else sel["conditions"]
            for condition in conds:
                seed = perception.derive_seed(state["run_id"], "related", source.name, condition)
                severity = low + (train_high - low) * ((seed % 1000) / 999)
                r = perception.render_stress(state["domain"], source, condition, severity, seed,
                                             out / f"rel_{source.stem}_{condition}.png")
                records.append({**r, "origin": "related"})
        path = run_dir(state["run_id"]) / "generated.json"
        path.write_text(json.dumps(records), encoding="utf-8")
        own = sum(r["origin"] == "selected" for r in records)
        return ({"generated_file": relpath(path), "n_generated": len(records)},
                f"Generated {len(records)} images: {own} variants of your image and {len(records) - own} from "
                f"{len(related)} related training images that contain the same classes. Pixel-aligned "
                f"transforms only, so the human annotations stay valid.",
                {"images": [{"url": url(r["image_path"]), "condition": r["condition"], "severity": r["severity"],
                             "origin": r["origin"]} for r in records[:own] + records[own:own + 12]],
                 "selected": own, "related": len(records) - own})

    def evaluate_generated(state: LoopState):
        device = (state.get("config") or {}).get("device")
        path = PROJECT_ROOT / state["generated_file"]
        records = json.loads(path.read_text(encoding="utf-8"))
        tick = progress(state["run_id"], "evaluate_generated", "generated images scored")
        truth_cache: dict[str, list] = {}
        for i, r in enumerate(records, 1):
            if r["source_image"] not in truth_cache:
                truth_cache[r["source_image"]] = perception.ground_truth(state["domain"], PROJECT_ROOT / r["source_image"])
            r["predictions"] = perception.predict(store, state["parent_model"], PROJECT_ROOT / r["image_path"],
                                                  device=device)
            r["ground_truth"] = truth_cache[r["source_image"]]
            r["score"] = perception.score(r["predictions"], r["ground_truth"])
            if i % 8 == 0 or i == len(records):
                tick(i, len(records))
        path.write_text(json.dumps(records), encoding="utf-8")
        failing = [r for r in records if any(o["status"] != "correct" for o in r["score"]["objects"])
                   or r["score"].get("fp", 0) > 0]
        missed = sum(sum(o["status"] != "correct" for o in r["score"]["objects"]) for r in failing)
        fp_total = sum(r["score"].get("fp", 0) for r in failing)
        own = [r for r in failing if r["origin"] == "selected"]
        return ({"n_failing": len(failing)},
                f"{len(failing)} of {len(records)} generated images expose a failure ({missed} object errors, "
                f"{fp_total} false positives); {len(own)} of them are variants of your image.",
                {"failing": len(failing), "total": len(records),
                 "examples": [{"url": url(r["image_path"]), "condition": r["condition"], "severity": r["severity"],
                               "origin": r["origin"], "predictions": r["predictions"],
                               "ground_truth": r["ground_truth"], "objects": r["score"]["objects"]}
                              for r in (own + [r for r in failing if r["origin"] == "related"])[:8]]})

    def verify_failures(state: LoopState):
        path = PROJECT_ROOT / state["generated_file"]
        records = json.loads(path.read_text(encoding="utf-8"))
        dom_pools = pools(state["domain"])
        reserved = {relpath(p) for key in ("heldout", "calibration", "final_test") for p in dom_pools[key]}
        counts = {"verified": 0, "no_failure": 0, "not_reproducible": 0, "label_ambiguous": 0,
                  "reserved_source": 0}
        scratch = run_dir(state["run_id"]) / "verify.png"
        for r in records:
            # The generator flags annotations whose visibility the condition may destroy (e.g. under a
            # glare bloom); a failure only counts if it is on an object whose label stays trustworthy
            # or is a verified false positive (e.g. background hallucination / duplicate).
            ambiguous = {a["annotation_index"] for a in r.get("ambiguous_annotations", [])}
            failed = {o["gt_index"] for o in r["score"]["objects"] if o["status"] != "correct"}
            fp_count = int(r["score"].get("fp", 0))
            r["trusted_failures"] = sorted(failed - ambiguous)
            r["fp_count"] = fp_count
            if not failed and fp_count == 0:
                r["verification"] = "no_failure"
            elif r["source_image"] in reserved:
                r["verification"] = "reserved_source"
            elif failed and not r["trusted_failures"] and fp_count == 0:
                r["verification"] = "label_ambiguous"
            elif not perception.verify_render(state["domain"], r, scratch):
                r["verification"] = "not_reproducible"
            else:
                r["verification"] = "verified"
            counts[r["verification"]] += 1
        path.write_text(json.dumps(records), encoding="utf-8")
        return ({"n_verified": counts["verified"]},
                f"{counts['verified']} verified hard cases: re-rendered from provenance with identical SHA-256 and "
                f"failing on trustworthy labels or false positives. Excluded: {counts['label_ambiguous']} whose "
                f"failures were all on visibility-ambiguous objects, "
                f"{counts['not_reproducible']} not reproducible, {counts['no_failure']} without a failure.", counts)

    def store_hard_cases(state: LoopState):
        records = json.loads((PROJECT_ROOT / state["generated_file"]).read_text(encoding="utf-8"))
        stored = 0
        for index, r in enumerate(records):
            if r.get("verification") != "verified":
                continue
            objects = r["score"]["objects"]
            store.add_hard_case({
                "case_id": f"{state['run_id']}-{index:03d}", "run_id": state["run_id"], "domain": state["domain"],
                "origin": r["origin"], "source_image": r["source_image"], "condition": r["condition"],
                "severity": r["severity"], "seed": r["seed"], "image_path": r["image_path"], "sha256": r["sha256"],
                "status": "verified", "approval": "pending", "failure_types": r["score"]["failure_types"],
                "n_objects": len(objects), "n_failed": sum(o["status"] != "correct" for o in objects),
                "ground_truth": r["ground_truth"], "pred_before": {"predictions": r["predictions"], "objects": objects},
                "pred_after": None, "model_before": state["parent_model"], "model_after": None, "reviewer": None,
                "created_at": now()})
            stored += 1
        updates: dict[str, Any] = {}
        if stored == 0:
            updates["skip_reason"] = ("No verified hard cases: the current model already handles the selected "
                                      "conditions on these images, so there is nothing to learn from this run.")
        return (updates, f"Stored {stored} hard cases in SQLite with source image, condition, severity, seed and "
                         f"SHA-256 provenance; label status: verified, awaiting human approval.", {"stored": stored})

    def freeze_heldout(state: LoopState):
        config, sel = state["config"], state["selection"]
        device = config.get("device")
        benchmark_id = config.get("benchmark_id") or f"{state['domain']}-v1"
        items = evaluation.build_heldout(state["domain"], state["run_id"], sel["conditions"], tuple(sel["band"]),
                                         config["heldout_size"], run_dir(state["run_id"]), benchmark_id=benchmark_id)
        store.save_heldout(state["run_id"], state["domain"], items)
        results = evaluation.evaluate_items(store, state["parent_model"], state["domain"], items,
                                            progress(state["run_id"], "freeze_heldout", "held-out images scored"),
                                            device=device)
        stressed, clean = evaluation.split_sets(results)
        before = {
            "stressed": perception.aggregate(stressed),
            "clean": perception.aggregate(clean),
            "fp_diagnostics": perception.aggregate_fp_diagnostics(stressed + clean),
        }
        store.add_evaluation(state["run_id"], state["domain"], state["parent_model"], "heldout", before, results)
        failed = before["stressed"]["fn"] + before["clean"]["fn"]
        return ({"before": before},
                f"Froze {len(clean)} held-out images never used for training × (clean + "
                f"{len(sel['conditions'])} conditions) = {len(items)} images, "
                f"{before['stressed']['objects'] + before['clean']['objects']} objects. Current model: stressed "
                f"recall {before['stressed']['recall']:.3f}, clean recall {before['clean']['recall']:.3f}; "
                f"{failed} held-out cases currently fail.", before)

    def human_approval(state: LoopState):
        run = store.get_run(state["run_id"])
        cases = store.hard_cases(run_id=state["run_id"])
        if run["status"] != "awaiting_approval" and not (run["summary"] or {}).get("approval_decision"):
            store.update_run(state["run_id"], status="awaiting_approval")
            store.add_event(state["run_id"], "approval_requested", "human_approval",
                            f"{len(cases)} verified hard cases are waiting for review.", {"cases": len(cases)})
        decision = interrupt({"run_id": state["run_id"], "cases": len(cases)})
        store.update_run(state["run_id"], status="running")
        rejected = set(decision.get("rejected_case_ids") or [])
        approved_ids = [] if not decision.get("approved") else [c["case_id"] for c in cases if c["case_id"] not in rejected]
        for c in cases:
            store.update_hard_case(c["case_id"], approval="approved" if c["case_id"] in approved_ids else "rejected",
                                   reviewer=decision.get("reviewer"))
        approval = {"approved": bool(approved_ids), "reviewer": decision.get("reviewer"),
                    "approved_cases": len(approved_ids), "rejected_cases": len(cases) - len(approved_ids),
                    "at": now()}
        updates: dict[str, Any] = {"approval": approval}
        if not approved_ids:
            updates["skip_reason"] = "The reviewer rejected the training batch; the model was not retrained."
        return (updates, f"Reviewed by {approval['reviewer']}: {approval['approved_cases']} approved, "
                         f"{approval['rejected_cases']} rejected.", approval)

    def prepare_dataset(state: LoopState):
        config = state["config"]
        cases = store.hard_cases(run_id=state["run_id"], approval="approved")
        dom_pools = pools(state["domain"])
        reserved_paths = {p for key in ("heldout", "calibration", "final_test") for p in dom_pools[key]}
        reserved_rel = {relpath(p) for p in reserved_paths}
        heldout_sha = {i.get("sha256") for i in store.heldout(state["run_id"])}
        rng = random.Random(perception.derive_seed(state["run_id"], "replay"))
        related = sorted({PROJECT_ROOT / c["source_image"] for c in cases if c["origin"] == "related"})
        hc_source_paths = {PROJECT_ROOT / c["source_image"] for c in cases}
        train_pool = [p for p in split_images(state["domain"], "train")
                      if p not in (hc_source_paths if config.get("class_balanced_replay") else set(related))]
        negatives = [p for p in train_pool if not label_classes(state["domain"], p)]
        positives = [p for p in train_pool if label_classes(state["domain"], p)]
        rng.shuffle(negatives)
        rng.shuffle(positives)
        n_replay = max(1 if config.get("class_balanced_replay") else len(related),
                       int(round(len(cases) * config["replay_ratio"])))
        neg_frac = float(config.get("negative_replay_fraction", 0.1 if not config.get("class_balanced_replay") else 0.0))
        n_neg = min(len(negatives), int(round(n_replay * neg_frac))) if (negatives and neg_frac > 0) else 0

        # Multi-generation replay memory: when adapting a non-base model, retain prior verified hard cases
        prior_cases: list[dict] = []
        mg_frac = float(config.get("multigen_replay_fraction", 0.0) or 0.0)
        if mg_frac > 0 and state["parent_model"] != f"{state['domain']}-base":
            mg_target = max(1, int(round(len(cases) * mg_frac)))
            promoted_runs = {m["run_id"] for m in store.models(state["domain"])
                             if m["status"] in ("promoted", "base") and m.get("run_id")}
            all_approved_mg = [c for c in store.hard_cases(domain=state["domain"], approval="approved")
                               if c["run_id"] != state["run_id"]
                               and c["source_image"] not in reserved_rel
                               and (PROJECT_ROOT / c["image_path"]).is_file()]
            # Prioritize previously recovered/promoted cases over cases from rejected runs
            promoted_mg = [c for c in all_approved_mg
                           if c.get("model_after") == state["parent_model"] or c["run_id"] in promoted_runs]
            fallback_mg = [c for c in all_approved_mg if c not in promoted_mg]
            rng.shuffle(promoted_mg)
            rng.shuffle(fallback_mg)
            seen_mg_seqs: set[str] = set()
            for c in promoted_mg + fallback_mg:
                seq = source_group(state["domain"], PROJECT_ROOT / c["source_image"])
                if seq not in seen_mg_seqs:
                    seen_mg_seqs.add(seq)
                    prior_cases.append(c)
                if len(prior_cases) >= mg_target:
                    break

        if config.get("class_balanced_replay") and positives:
            by_cls: dict[int, list[Path]] = {}
            cls_freq: dict[int, int] = {}
            for p in positives:
                for cid in label_classes(state["domain"], p):
                    by_cls.setdefault(cid, []).append(p)
                    cls_freq[cid] = cls_freq.get(cid, 0) + 1
            rare_order = sorted(cls_freq, key=lambda c: cls_freq[c])
            balanced, seen = [], set(negatives[:n_neg])
            while n_neg + len(balanced) < n_replay:
                progressed = False
                for cid in rare_order:
                    while by_cls[cid]:
                        cand = by_cls[cid].pop()
                        if cand not in seen:
                            seen.add(cand)
                            balanced.append(cand)
                            progressed = True
                            break
                    if n_neg + len(balanced) >= n_replay:
                        break
                if not progressed:
                    break
            replay = (negatives[:n_neg] + balanced + positives)[:n_replay]
        else:
            replay = (related + negatives[:n_neg] + positives)[:n_replay]

        all_cases = cases + prior_cases
        repairs: list[str] = []
        # Bounded automatic repair: if replay lacks rare classes present in positives, swap common-class tail
        if config.get("class_balanced_replay") and positives and replay:
            rep_cls_counts: dict[int, int] = {}
            for p in replay:
                for cid in label_classes(state["domain"], p):
                    rep_cls_counts[cid] = rep_cls_counts.get(cid, 0) + 1
            missing_rare = [cid for cid in sorted(get_domain(state["domain"]).class_names)
                            if rep_cls_counts.get(cid, 0) == 0]
            if missing_rare:
                swapped = 0
                rep_set = set(replay)
                for cid in missing_rare:
                    cand = next((p for p in positives if p not in rep_set and cid in label_classes(state["domain"], p)), None)
                    if cand is not None and len(replay) > swapped:
                        replay[-(swapped + 1)] = cand
                        rep_set.add(cand)
                        swapped += 1
                if swapped:
                    repairs.append(f"swapped {swapped} replay slots to cover missing classes {missing_rare[:swapped]}")

        # Warn thresholds informed by Phase 4 (49-seq autonomous & 50-seq KD50) without rejecting valid runs
        min_seq = int(config.get("min_unique_hc_sequences", 1))
        warn_seq = int(config.get("warn_unique_hc_sequences", 40 if state["domain"] == "idd" else 5))
        if len(all_cases) < 10:
            min_seq, warn_seq = 1, 1  # small smoke runs
        readiness = training.assess_dataset_readiness(
            state["domain"], all_cases, replay, reserved_rel, heldout_sha,
            min_unique_sequences=min_seq, warn_unique_sequences=warn_seq,
        )
        if repairs:
            readiness["repairs"] = repairs
            if readiness["status"] == "PASS":
                readiness["status"] = "REPAIRED"
        if readiness["status"] == "FAIL":
            raise RuntimeError("Data-readiness gate failed: " + "; ".join(readiness["fatal_errors"]))

        cal_val = list(dom_pools["calibration"][:min(12, len(dom_pools["calibration"]))])
        info = training.write_dataset(state["domain"], run_dir(state["run_id"]) / "dataset", all_cases, replay,
                                      val_images=cal_val)
        hc_seqs = {source_group(state["domain"], PROJECT_ROOT / c["source_image"]) for c in all_cases}
        rep_seqs = {source_group(state["domain"], p) for p in replay}
        sources = {c["source_image"] for c in all_cases} | {relpath(p) for p in replay}
        dataset = {"hard_cases": info["hard_cases"], "new_hard_cases": len(cases),
                   "prior_gen_hard_cases": len(prior_cases), "replay": info["replay"],
                   "val_images": info["val_images"], "negative_replay": n_neg, "total": info["total"],
                   "unique_hc_sources": len({c["source_image"] for c in all_cases}),
                   "unique_hc_sequences": len(hc_seqs), "unique_replay_sequences": len(rep_seqs),
                   "unique_total_sequences": len(hc_seqs | rep_seqs),
                   "readiness": readiness,
                   "config": relpath(info["config"]), "leakage_check": "passed",
                   "heldout_images": len(reserved_rel), "training_sources": len(sources)}
        return ({"dataset": dataset},
                f"Training set: {info['hard_cases']} hard cases ({len(hc_seqs)} sequences) + {info['replay']} clean "
                f"replay = {info['total']} ({len(hc_seqs | rep_seqs)} total sequences). Readiness: {readiness['status']}.",
                dataset)

    def retrain(state: LoopState):
        config, dom = state["config"], get_domain(state["domain"])
        parent = store.get_model(state["parent_model"])
        out = run_dir(state["run_id"])

        def on_epoch(info: dict) -> None:
            losses = ", ".join(f"{k} {v:.3f}" for k, v in info["losses"].items())
            store.add_event(state["run_id"], "epoch", "retrain", f"epoch {info['epoch']}/{info['epochs']}: {losses}",
                            info)

        telemetry: dict[str, Any] = {}
        kd_weight = float(config.get("kd_weight", 0.0) or 0.0)
        if kd_weight > 0:
            weights, kd_tel = continual.finetune_continual(
                PROJECT_ROOT / parent["path"],
                PROJECT_ROOT / state["dataset"]["config"],
                out,
                epochs=config["epochs"],
                batch=config["batch"],
                lr0=config["lr0"],
                seed=config["seed"],
                freeze=config.get("freeze", 0),
                device=config.get("device"),
                teacher_checkpoint=PROJECT_ROOT / parent["path"],
                kd_weight=kd_weight,
                kd_conf_thresh=float(config.get("kd_conf_thresh", 0.35)),
                on_epoch=on_epoch,
            )
            telemetry.update(kd_tel)
        else:
            weights = training.finetune(PROJECT_ROOT / parent["path"], PROJECT_ROOT / state["dataset"]["config"], out,
                                        epochs=config["epochs"], batch=config["batch"], lr0=config["lr0"],
                                        seed=config["seed"], on_epoch=on_epoch, freeze=config.get("freeze", 0),
                                        device=config.get("device"), telemetry_out=telemetry)
        version = f"{dom.key}-{state['run_id']}"
        target = ROOT / "models" / f"{version}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, target)
        model = store.register_model(version, dom.key, target, parent["version"], state["run_id"], "candidate")
        store.update_run(state["run_id"], candidate_model=version)
        kd_note = f", KD w={kd_weight}" if kd_weight > 0 else ""
        return ({"candidate_model": version, "train_telemetry": telemetry},
                f"Fine-tuned {parent['version']} for {config['epochs']} epochs on {state['dataset']['total']} images "
                f"(lr {config['lr0']}, batch {telemetry.get('actual_batch', telemetry.get('batch', config['batch']))}, "
                f"backbone layers frozen: {config.get('freeze', 0)}{kd_note}, "
                f"{telemetry.get('optimizer_steps', '?')} optimizer steps, "
                f"device={telemetry.get('device', 'cpu')}, peak_mem={telemetry.get('peak_memory_mb', 0):.0f} MiB). "
                f"Candidate {version} (SHA-256 {model['sha256'][:12]}…).",
                {"candidate": version, "telemetry": telemetry})

    def regression_evaluation(state: LoopState):
        device = (state.get("config") or {}).get("device")
        items = store.heldout(state["run_id"])
        results = evaluation.evaluate_items(store, state["candidate_model"], state["domain"], items,
                                            progress(state["run_id"], "regression_evaluation",
                                                     "held-out images re-scored"),
                                            device=device)
        stressed, clean = evaluation.split_sets(results)
        after = {
            "stressed": perception.aggregate(stressed),
            "clean": perception.aggregate(clean),
            "fp_diagnostics": perception.aggregate_fp_diagnostics(stressed + clean),
        }
        store.add_evaluation(state["run_id"], state["domain"], state["candidate_model"], "heldout", after, results)
        before_results = store.evaluation(state["run_id"], state["parent_model"], "heldout")["objects"]
        b_stressed, b_clean = evaluation.split_sets(before_results)
        recovery = {"stressed": evaluation.compare(b_stressed, stressed), "clean": evaluation.compare(b_clean, clean),
                    "all": evaluation.compare(before_results, results)}
        verdict = evaluation.gate(state["before"]["stressed"], after["stressed"], state["before"]["clean"],
                                  after["clean"], recovery["all"],
                                  before_items=before_results, after_items=results)
        for case in store.hard_cases(run_id=state["run_id"], approval="approved"):
            predictions = perception.predict(store, state["candidate_model"], PROJECT_ROOT / case["image_path"],
                                             device=device)
            store.update_hard_case(case["case_id"], model_after=state["candidate_model"],
                                   pred_after={"predictions": predictions,
                                               "objects": perception.score(predictions, case["ground_truth"])["objects"],
                                               "note": "this image was in the training set"})
        t = recovery["all"]["totals"]
        pct = f"{t['recovered_pct']:.1f}%" if t["recovered_pct"] is not None else "n/a"
        return ({"after": after, "recovery": recovery, "gate": verdict},
                f"Recovered {t['recovered']} of {t['previously_failed']} previously failed held-out cases ({pct}); "
                f"{t['newly_broken']} newly broken. Stressed recall {state['before']['stressed']['recall']:.3f} → "
                f"{after['stressed']['recall']:.3f}, clean recall {state['before']['clean']['recall']:.3f} → "
                f"{after['clean']['recall']:.3f}. Regression gate: {verdict['status']}.",
                {"gate": verdict, "totals": t})

    def register_model(state: LoopState):
        version, status = state["candidate_model"], state["gate"]["status"]
        if status == "PASS":
            store.promote(version)
            message = f"Gate PASS: {version} is now the current {state['domain']} model."
        else:
            store.set_model_status(version, "rejected")
            message = (f"Gate {status}: {version} rejected; {state['parent_model']} stays current. "
                       + "; ".join(state["gate"]["reasons"]))
        return {}, message, {"status": status, "current": store.current_model(state["domain"])["version"]}

    def report(state: LoopState):
        run_id = state["run_id"]
        status = "failed" if state.get("failed") else "completed"
        summary = store.merge_summary(
            run_id, clean=state.get("clean", {}) and {k: state["clean"][k] for k in ("precision", "recall", "f1")},
            selection=state.get("selection"), n_generated=state.get("n_generated"), n_failing=state.get("n_failing"),
            n_verified=state.get("n_verified"), approval=state.get("approval"), dataset=state.get("dataset"),
            train_telemetry=state.get("train_telemetry"),
            before=state.get("before"), after=state.get("after"), gate=state.get("gate"),
            recovery=state.get("recovery"), skip_reason=state.get("skip_reason"), error=state.get("error"),
            finished_at=now())
        (run_dir(run_id) / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        store.update_run(run_id, status=status, error=state.get("error"), stage="report")
        outcome = (state.get("error") or state.get("skip_reason")
                   or (f"Gate {state['gate']['status']}." if state.get("gate") else "Finished."))
        return {}, f"Run {status}. {outcome}", {"status": status}

    # ------------------------------------------------------------------ wiring
    fns = {"load_inputs": load_inputs, "initial_inference": initial_inference, "identify_failures": identify_failures,
           "analyze_conditions": analyze_conditions, "select_stress_conditions": select_stress_conditions,
           "generate_hard_cases": generate_hard_cases, "evaluate_generated": evaluate_generated,
           "verify_failures": verify_failures, "store_hard_cases": store_hard_cases, "freeze_heldout": freeze_heldout,
           "human_approval": human_approval, "prepare_dataset": prepare_dataset, "retrain": retrain,
           "regression_evaluation": regression_evaluation, "register_model": register_model, "report": report}
    graph = StateGraph(LoopState)
    for name, _, _ in STAGES:
        graph.add_node(name, stage(name, fns[name]))
    graph.add_edge(START, "load_inputs")
    order = [name for name, _, _ in STAGES]
    for current, following in zip(order, order[1:]):
        if current == "report":
            continue

        def route(state: LoopState, following: str = following, current: str = current) -> str:
            if state.get("failed"):
                return "report"
            if current in ("store_hard_cases", "human_approval") and state.get("skip_reason"):
                return "report"
            return following

        targets = sorted({following, "report"})
        graph.add_conditional_edges(current, route, targets)
    graph.add_edge("report", END)
    return graph


@contextmanager
def compiled(store: Store) -> Iterator[Any]:
    path = ROOT / "graph_checkpoints.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False, timeout=30)
    connection.execute("PRAGMA journal_mode=WAL")
    try:
        yield build_graph(store).compile(checkpointer=SqliteSaver(connection))
    finally:
        connection.close()


def graph_structure(store: Store) -> dict:
    """Nodes and edges of the compiled graph (what the website draws)."""
    drawable = build_graph(store).compile().get_graph()
    return {"nodes": [{"id": n, "label": LABELS.get(n, n), "description": dict((s, d) for s, _, d in STAGES).get(n, "")}
                      for n in drawable.nodes if not n.startswith("__")],
            "edges": [{"source": e.source, "target": e.target, "conditional": bool(e.conditional)}
                      for e in drawable.edges if not e.source.startswith("__") and not e.target.startswith("__")]}
