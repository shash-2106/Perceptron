"""Knowledge-preserving continual learning for Ultralytics YOLO (Teacher-Student KD + Paired Consistency)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from src.closed_loop.hardware import peak_memory_mb, resolve_device


def compute_kd_loss(
    student_preds: dict[str, Any],
    teacher_preds: dict[str, Any],
    replay_indices: list[int],
    batch_idx: torch.Tensor,
    *,
    kd_conf_thresh: float = 0.35,
    box_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute confidence-gated knowledge distillation loss on clean replay items only.

    * Never applied to ``hc_`` (hard-case) items so the teacher cannot block correction of
      verified perception failures.
    * Never applied to background-only images (zero GT boxes) so teacher hallucinations are
      not distilled.
    * Masks out low-confidence teacher anchors (< ``kd_conf_thresh``).
    """
    device = student_preds["scores"].device
    zero = torch.zeros((), device=device, dtype=student_preds["scores"].dtype)
    valid_indices = [i for i in replay_indices if bool((batch_idx == i).any().item())]
    if not valid_indices:
        return zero, {"kd_cls": 0.0, "kd_box": 0.0, "kd_anchors": 0}

    idx_t = torch.tensor(valid_indices, device=device, dtype=torch.long)
    s_scores = student_preds["scores"].index_select(0, idx_t)  # [B_r, nc, A]
    t_scores = teacher_preds["scores"].index_select(0, idx_t).detach()
    s_boxes = student_preds["boxes"].index_select(0, idx_t)    # [B_r, 64, A]
    t_boxes = teacher_preds["boxes"].index_select(0, idx_t).detach()

    t_probs = torch.sigmoid(t_scores)
    t_max = t_probs.max(dim=1).values  # [B_r, A]
    conf_mask = t_max >= kd_conf_thresh
    n_anchors = int(conf_mask.sum().item())
    if n_anchors == 0:
        return zero, {"kd_cls": 0.0, "kd_box": 0.0, "kd_anchors": 0}

    mask_cls = conf_mask.unsqueeze(1).expand_as(s_scores)
    cls_loss = F.binary_cross_entropy_with_logits(s_scores[mask_cls], t_probs[mask_cls], reduction="mean")

    mask_box = conf_mask.unsqueeze(1).expand_as(s_boxes)
    box_loss = F.smooth_l1_loss(s_boxes[mask_box], t_boxes[mask_box], reduction="mean")

    total = cls_loss + box_weight * box_loss
    return total, {
        "kd_cls": round(float(cls_loss.detach().item()), 5),
        "kd_box": round(float(box_loss.detach().item()), 5),
        "kd_anchors": n_anchors,
    }


def finetune_continual(
    parent_checkpoint: Path,
    data_config: Path,
    out_dir: Path,
    *,
    epochs: int,
    batch: int,
    lr0: float,
    seed: int = 42,
    freeze: int = 10,
    device: str | None = None,
    teacher_checkpoint: Path | None = None,
    kd_weight: float = 0.5,
    kd_conf_thresh: float = 0.35,
    on_epoch: Callable[[dict], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Fine-tune student checkpoint with optional frozen Teacher-Student KD on clean replay."""
    from ultralytics import YOLO

    target_device = resolve_device(device)["device"]
    t0 = time.perf_counter()
    model = YOLO(str(parent_checkpoint))

    teacher_model = None
    if teacher_checkpoint is not None and kd_weight > 0:
        t_yolo = YOLO(str(teacher_checkpoint))
        teacher_model = t_yolo.model.to(target_device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    steps = [0]
    kd_epoch_logs: list[dict[str, float]] = []
    kd_batch_accum = {"loss": 0.0, "anchors": 0, "batches": 0}

    def on_train_start(trainer) -> None:
        if teacher_model is None:
            return
        teacher_model.to(trainer.device)
        teacher_model.eval()
        base_criterion = trainer.model.init_criterion()

        def kd_criterion(preds, batch_dict):
            sup_loss, loss_items = base_criterion(preds, batch_dict)
            im_files = batch_dict.get("im_file") or []
            replay_idx = [i for i, f in enumerate(im_files) if Path(f).name.startswith("replay_")]
            if not replay_idx:
                return sup_loss, loss_items
            with torch.no_grad():
                t_raw = teacher_model(batch_dict["img"])
                t_preds = t_raw[1] if isinstance(t_raw, (tuple, list)) else t_raw
            kd_loss, kd_stats = compute_kd_loss(
                preds,
                t_preds,
                replay_idx,
                batch_dict["batch_idx"],
                kd_conf_thresh=kd_conf_thresh,
            )
            kd_batch_accum["loss"] += float(kd_loss.detach().item())
            kd_batch_accum["anchors"] += kd_stats["kd_anchors"]
            kd_batch_accum["batches"] += 1
            return sup_loss + kd_weight * kd_loss, loss_items

        trainer.model.criterion = kd_criterion

    def on_batch_end(_trainer) -> None:
        steps[0] += 1

    def on_epoch_end(trainer) -> None:
        losses = trainer.label_loss_items(trainer.tloss, prefix="train") if trainer.tloss is not None else {}
        kd_avg = (kd_batch_accum["loss"] / kd_batch_accum["batches"]) if kd_batch_accum["batches"] else 0.0
        kd_epoch_logs.append({
            "epoch": int(trainer.epoch) + 1,
            "kd_loss": round(kd_avg, 5),
            "kd_anchors": kd_batch_accum["anchors"],
        })
        kd_batch_accum["loss"] = 0.0
        kd_batch_accum["anchors"] = 0
        kd_batch_accum["batches"] = 0
        if on_epoch is not None:
            on_epoch({
                "epoch": int(trainer.epoch) + 1,
                "epochs": int(trainer.epochs),
                "losses": {k.replace("train/", ""): round(float(v), 4) for k, v in losses.items()},
                "kd_loss": round(kd_avg, 5),
            })

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_train_epoch_end", on_epoch_end)

    out_dir = out_dir.resolve()
    model.train(
        data=str(data_config),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        nbs=batch,
        device=target_device,
        workers=0,
        val=False,
        plots=False,
        project=str(out_dir),
        name="train",
        exist_ok=True,
        amp=False,
        optimizer="SGD",
        lr0=lr0,
        lrf=0.1,
        momentum=0.9,
        warmup_epochs=1,
        mosaic=0.0,
        close_mosaic=0,
        freeze=freeze or None,
        seed=seed,
        deterministic=True,
        verbose=True,
    )
    weights = out_dir / "train" / "weights" / "last.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Training finished without producing {weights}")

    telemetry = {
        "device": target_device,
        "batch": batch,
        "nbs": batch,
        "optimizer": "SGD",
        "lr0": lr0,
        "freeze": freeze,
        "epochs": epochs,
        "kd_enabled": bool(teacher_model is not None),
        "kd_weight": kd_weight if teacher_model is not None else 0.0,
        "kd_conf_thresh": kd_conf_thresh if teacher_model is not None else None,
        "kd_epoch_logs": kd_epoch_logs,
        "optimizer_steps": steps[0],
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "peak_memory_mb": peak_memory_mb(target_device),
    }
    (out_dir / "train_telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    return weights, telemetry
