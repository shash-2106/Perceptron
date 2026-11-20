"""Convert the public DeepPCB release into the YOLO layout expected by configs/domain1_pcb.yaml.

Source layout (github.com/tangsanli5201/DeepPCB): PCBData/trainval.txt and test.txt list
``groupX/X/<id>.jpg groupX/X_not/<id>.txt``; the tested image is ``<id>_test.jpg`` and each
label line is ``x1 y1 x2 y2 type`` with 1 open, 2 short, 3 mousebite, 4 spur, 5 copper, 6 pin-hole.

The official split is kept: trainval (1,000) -> images/train, test (500) -> images/val.
DeepPCB types are mapped onto the existing PCB checkpoint's class indices *by name*
(0 Open, 1 Short, 2 Mousebite, 3 Spur, 4 Missing-hole, 5 Copper); DeepPCB has no
"missing hole" class, and its pin-hole defect is mapped to Missing-hole as the nearest
equivalent. This mapping is recorded in the manifest written next to the data.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

DEEPPCB_TO_MODEL = {1: 0, 2: 1, 3: 2, 4: 3, 5: 5, 6: 4}
DEEPPCB_NAMES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole"}
IMAGE_SIZE = 640


def convert_deeppcb(raw_root: Path = Path("data/raw/pcb/DeepPCB_public/PCBData"),
                    out_root: Path = Path("data/processed/pcb")) -> dict:
    if not (raw_root / "trainval.txt").is_file():
        raise FileNotFoundError(f"DeepPCB not found at {raw_root} (expected trainval.txt)")
    counts = {}
    for list_name, split in (("trainval.txt", "train"), ("test.txt", "val")):
        image_dir, label_dir = out_root / "images" / split, out_root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        n_images = n_boxes = 0
        for line in (raw_root / list_name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            image_rel, label_rel = line.split()
            source = raw_root / image_rel.replace(".jpg", "_test.jpg")
            label = raw_root / label_rel
            if not source.is_file() or not label.is_file():
                raise FileNotFoundError(f"Missing DeepPCB pair: {source} / {label}")
            target = image_dir / source.name
            if not target.exists():
                shutil.copy2(source, target)
            rows = []
            for raw in label.read_text(encoding="utf-8").splitlines():
                parts = raw.replace(",", " ").split()
                if len(parts) < 5:
                    continue
                x1, y1, x2, y2, kind = (int(float(v)) for v in parts[:5])
                if kind not in DEEPPCB_TO_MODEL or x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Invalid DeepPCB annotation in {label}: {raw!r}")
                cx, cy = (x1 + x2) / 2 / IMAGE_SIZE, (y1 + y2) / 2 / IMAGE_SIZE
                w, h = (x2 - x1) / IMAGE_SIZE, (y2 - y1) / IMAGE_SIZE
                rows.append(f"{DEEPPCB_TO_MODEL[kind]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            (label_dir / (source.stem + ".txt")).write_text("\n".join(rows) + "\n", encoding="utf-8")
            n_images += 1
            n_boxes += len(rows)
        counts[split] = {"images": n_images, "boxes": n_boxes}
    manifest = {
        "source": "https://github.com/tangsanli5201/DeepPCB (public release, official trainval/test split)",
        "converted_at": datetime.now(timezone.utc).isoformat(),
        "class_mapping": {DEEPPCB_NAMES[k]: v for k, v in DEEPPCB_TO_MODEL.items()},
        "note": "DeepPCB pin-hole mapped to the checkpoint's 'Missing-hole' class (nearest equivalent).",
        "splits": counts,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
