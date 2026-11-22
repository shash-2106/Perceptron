"""Domain registry: datasets, checkpoints, observation conditions and fixed image pools.

Each domain's ``val`` split is divided once, deterministically (SHA-1 of the file name), into
  * a **held-out pool**: never shown in the image picker, never trained on; before/after
    evaluation draws from it, and
  * a **probe pool**: the images offered in the Test Lab picker.
Training data only ever comes from the ``train`` split plus variants of the picked probe image.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
HELDOUT_FRACTION = 0.4


@dataclass(frozen=True)
class Condition:
    name: str
    label: str
    trainable: bool  # label-preserving -> may be used to generate training hard cases
    note: str = ""


@dataclass(frozen=True)
class Domain:
    key: str
    title: str
    subtitle: str
    generator_domain: str  # domain name understood by ProceduralScenarioGenerator
    dataset_config: str
    base_checkpoint: str
    object_word: str  # "obstacle" / "defect"
    conditions: tuple[Condition, ...]
    caveat: str = ""
    defaults: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ paths
    @property
    def dataset_root(self) -> Path:
        options = yaml.safe_load((PROJECT_ROOT / self.dataset_config).read_text(encoding="utf-8"))
        return (PROJECT_ROOT / options["path"]).resolve()

    def split_dir(self, split: str) -> Path:
        return self.dataset_root / "images" / split

    @property
    def class_names(self) -> dict[int, str]:
        options = yaml.safe_load((PROJECT_ROOT / self.dataset_config).read_text(encoding="utf-8"))
        names = options["names"]
        return {i: str(n) for i, n in enumerate(names)} if isinstance(names, list) else \
            {int(k): str(v) for k, v in names.items()}

    def condition(self, name: str) -> Condition:
        for c in self.conditions:
            if c.name == name:
                return c
        raise ValueError(f"Unknown {self.key} observation condition {name!r}")

    @property
    def trainable_conditions(self) -> list[str]:
        return [c.name for c in self.conditions if c.trainable]

    def available(self) -> tuple[bool, str]:
        if not (PROJECT_ROOT / self.base_checkpoint).is_file():
            return False, f"checkpoint missing: {self.base_checkpoint}"
        for split in ("train", "val"):
            if not self.split_dir(split).is_dir():
                return False, f"dataset split missing: {self.split_dir(split)}"
        return True, ""


DOMAINS: dict[str, Domain] = {
    "idd": Domain(
        key="idd", title="Autonomous driving", subtitle="IDD-AW · YOLOv8m", generator_domain="driving",
        dataset_config="configs/domain2_idd.yaml", base_checkpoint="iddaw_yolov8m_baseline/weights/best.pt",
        object_word="obstacle",
        conditions=(
            Condition("fog", "Fog", True),
            Condition("rain", "Rain", True),
            Condition("glare", "Night glare", True),
            Condition("low_light", "Low light", True),
            Condition("occlusion", "Wiper occlusion", False,
                      "can hide objects, so labels may no longer be valid: test only, never used for training"),
        ),
        defaults={"related_images": 24, "variant_seeds": 2, "heldout_size": 48, "epochs": 10, "batch": 8, "freeze": 10,
                  "lr0": 0.002, "replay_ratio": 1.0, "max_conditions": 2},
    ),
    "pcb": Domain(
        key="pcb", title="PCB inspection", subtitle="DeepPCB · YOLOv8s", generator_domain="pcb",
        dataset_config="configs/domain1_pcb.yaml", base_checkpoint="experiments/domain1_pcb/best.pt",
        object_word="defect",
        conditions=(
            Condition("lighting_variations", "Uneven lighting", True),
            Condition("reflections", "Specular reflections", True),
            Condition("blur", "Defocus blur", True),
            Condition("occlusion", "Dust contamination", False,
                      "particles can cover small defects, so labels may no longer be valid: test only"),
        ),
        caveat="The PCB checkpoint was trained on a different PCB dataset (not DeepPCB); its DeepPCB "
               "results therefore also reflect that dataset mismatch. DeepPCB pin-hole is mapped to "
               "'Missing-hole'.",
        defaults={"related_images": 24, "variant_seeds": 2, "heldout_size": 60, "epochs": 10, "batch": 8, "freeze": 10,
                  "lr0": 0.002, "replay_ratio": 1.0, "max_conditions": 2},
    ),
}


def get_domain(key: str) -> Domain:
    try:
        return DOMAINS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown domain {key!r}; expected one of {sorted(DOMAINS)}") from exc


def relpath(path: Path | str) -> str:
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()


def abspath(rel: str) -> Path:
    path = (PROJECT_ROOT / rel).resolve()
    if PROJECT_ROOT not in path.parents:
        raise ValueError(f"Path escapes the project: {rel}")
    return path


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def _key(path: Path) -> str:
    return hashlib.sha1(path.name.encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def split_images(domain: str, split: str) -> tuple[Path, ...]:
    root = get_domain(domain).split_dir(split)
    return tuple(sorted((p for p in root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
                         and label_path(p).is_file()), key=lambda p: p.name))


@lru_cache(maxsize=None)
def pools(domain: str) -> dict[str, tuple[Path, ...]]:
    ordered = sorted(split_images(domain, "val"), key=_key)
    cut = int(len(ordered) * HELDOUT_FRACTION)
    return {"heldout": tuple(ordered[:cut]), "probe": tuple(sorted(ordered[cut:], key=lambda p: p.name))}


def read_labels(domain: str, image: Path, size: tuple[int, int]) -> list[dict]:
    """YOLO label file -> absolute XYXY ground truth (ground truth = human annotation, not prediction)."""
    width, height = size
    names = get_domain(domain).class_names
    objects = []
    for line in label_path(image).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        cid = int(fields[0])
        cx, cy, w, h = map(float, fields[1:])
        objects.append({"class_id": cid, "class_name": names.get(cid, str(cid)),
                        "bbox_xyxy": [round((cx - w / 2) * width, 2), round((cy - h / 2) * height, 2),
                                      round((cx + w / 2) * width, 2), round((cy + h / 2) * height, 2)]})
    return objects


@lru_cache(maxsize=None)
def label_classes(domain: str, image: Path) -> frozenset[int]:
    return frozenset(int(line.split()[0]) for line in label_path(image).read_text(encoding="utf-8").splitlines()
                     if line.strip())
