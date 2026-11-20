"""Sequence datasets: rendering splits, caching them as arrays, and loading them for training.

Every split is generated from deterministic seeds, registered in the database
(one ``samples`` row per sequence) and cached under
``artifacts/physical_state/datasets/<generator_version>/<profile>/``. The
*fingerprint* of a split (hash of its sample IDs and content hashes) is what the
regression gate compares to prove two models were evaluated on identical data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from src.physical_state.core.config import PerceptronConfig
from src.physical_state.core.exceptions import LeakageError, PerceptronError
from src.physical_state.core.logging_setup import get_logger
from src.physical_state.core.schemas import DEFECT_TYPES, SampleRecord, Split, defect_index, utc_now
from src.physical_state.simulation.base import RenderedSample
from src.physical_state.simulation.registry import create_simulator
from src.physical_state.simulation.sampler import ScenarioSampler
from src.physical_state.storage.database import PerceptronDatabase

LOGGER = get_logger("dataset")
DATASET_SPLITS = (Split.TRAIN, Split.VAL, Split.VAL_HARD, Split.TEST_CLEAN, Split.TEST_HARD, Split.TEST_HELDOUT)
ProgressCallback = Callable[[str, int, int], None]


def context_features(config: PerceptronConfig) -> list[str]:
    """Union of all environments' operating signals, in a fixed order (model input layout)."""
    names = {name for env in config.scenarios.environments.values() for name in env.context_features}
    return sorted(names)


def context_dimension(config: PerceptronConfig) -> int:
    return len(context_features(config)) + len(config.scenarios.environments)


def encode_context(record_context: Iterable[dict[str, float]], environment: str, config: PerceptronConfig,
                   ) -> np.ndarray:
    """Per-frame vector: known operating signals (0 where an environment has none) + environment one-hot."""
    features = context_features(config)
    environments = list(config.scenarios.environments)
    rows = []
    for frame in record_context:
        values = [float(frame.get(name, 0.0)) for name in features]
        one_hot = [1.0 if environment == name else 0.0 for name in environments]
        rows.append(values + one_hot)
    return np.asarray(rows, np.float32)


@dataclass
class SequenceArrays:
    frames: np.ndarray          # uint8   [N, T, H, W, 3]
    reference: np.ndarray       # uint8   [N, H, W, 3]
    context: np.ndarray         # float32 [N, T, C]
    changed: np.ndarray         # float32 [N]
    defect: np.ndarray          # int64   [N]   index into DEFECT_TYPES
    severity: np.ndarray        # float32 [N]   final-frame severity
    frame_present: np.ndarray   # float32 [N, T]
    masks: np.ndarray           # float32 [N, T, m, m]
    observable: np.ndarray      # bool    [N]
    onset: np.ndarray           # int64   [N]   -1 if unchanged
    observation_severity: np.ndarray  # float32 [N]
    sample_ids: np.ndarray      # str [N]
    scenario_ids: np.ndarray    # str [N]
    environments: np.ndarray    # str [N]
    conditions: np.ndarray      # str [N]  comma-separated condition names or "nominal"
    expected_decision: np.ndarray  # str [N]
    content_sha256: np.ndarray  # str [N]

    def __len__(self) -> int:
        return int(self.frames.shape[0])

    def subset(self, indices: np.ndarray | list[int]) -> "SequenceArrays":
        index = np.asarray(indices, dtype=np.int64)
        return SequenceArrays(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @staticmethod
    def concatenate(parts: list["SequenceArrays"]) -> "SequenceArrays":
        parts = [p for p in parts if len(p)]
        if not parts:
            raise PerceptronError("Cannot concatenate an empty list of datasets")
        return SequenceArrays(**{f.name: np.concatenate([getattr(p, f.name) for p in parts])
                                 for f in fields(SequenceArrays)})

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for sample_id, content in sorted(zip(self.sample_ids.tolist(), self.content_sha256.tolist())):
            digest.update(f"{sample_id}:{content}\n".encode("ascii"))
        return digest.hexdigest()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, **{f.name: getattr(self, f.name) for f in fields(self)})
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "SequenceArrays":
        with np.load(path, allow_pickle=False) as data:
            return cls(**{f.name: data[f.name] for f in fields(cls)})


def arrays_from_rendered(samples: list[RenderedSample], config: PerceptronConfig) -> SequenceArrays:
    if not samples:
        raise PerceptronError("No samples to convert")
    mask_size = config.model.heads.mask_size
    frames = np.stack([s.frames for s in samples])
    masks = np.stack([
        np.stack([cv2.resize(m, (mask_size, mask_size), interpolation=cv2.INTER_AREA) for m in s.masks])
        for s in samples]).astype(np.float32)
    truths = [s.ground_truth for s in samples]
    return SequenceArrays(
        frames=frames,
        reference=np.stack([s.reference for s in samples]),
        context=np.stack([encode_context(s.context, s.spec.environment, config) for s in samples]),
        changed=np.array([t.state_changed for t in truths], np.float32),
        defect=np.array([defect_index(t.defect_type) for t in truths], np.int64),
        severity=np.array([t.final_severity for t in truths], np.float32),
        frame_present=np.array([[f.defect_present for f in t.frames] for t in truths], np.float32),
        masks=masks,
        observable=np.array([t.observable for t in truths], bool),
        onset=np.array([-1 if t.onset_frame is None else t.onset_frame for t in truths], np.int64),
        observation_severity=np.array([s.spec.observation.max_severity for s in samples], np.float32),
        sample_ids=np.array([s.spec.sample_id() for s in samples]),
        scenario_ids=np.array([s.spec.scenario_id() for s in samples]),
        environments=np.array([s.spec.environment for s in samples]),
        conditions=np.array([",".join(s.spec.observation.names) or "nominal" for s in samples]),
        expected_decision=np.array([t.expected_decision.value for t in truths]),
        content_sha256=np.array([s.content_sha256 for s in samples]),
    )


def render_specs(config: PerceptronConfig, specs: list, *, database: PerceptronDatabase | None = None,
                 campaign_id: str | None = None, iteration: int | None = None,
                 progress: ProgressCallback | None = None, label: str = "render"
                 ) -> tuple[list[RenderedSample], SequenceArrays]:
    """Render specs (any mix of environments), register them in the DB, return samples and arrays."""
    simulators: dict = {}
    rendered = []
    for index, spec in enumerate(specs):
        if spec.environment not in simulators:
            simulators[spec.environment] = create_simulator(config, spec.environment)
        sample = simulators[spec.environment].render(spec)
        rendered.append(sample)
        if database is not None:
            database.insert_sample(sample.record(), campaign_id=campaign_id, iteration=iteration)
        if progress is not None and (index + 1) % 25 == 0:
            progress(label, index + 1, len(specs))
    return rendered, arrays_from_rendered(rendered, config)


# --------------------------------------------------------------------------- split cache


def dataset_dir(config: PerceptronConfig) -> Path:
    return config.path("artifacts_root") / "datasets" / config.settings.generator_version / config.settings.run_profile


def split_path(config: PerceptronConfig, environment: str, split: Split | str) -> Path:
    return dataset_dir(config) / f"{environment}__{Split(split).value}.npz"


def split_count(config: PerceptronConfig, split: Split | str) -> int:
    return int(getattr(config.split_sizes, Split(split).value))


def _manifest_path(config: PerceptronConfig) -> Path:
    return dataset_dir(config) / "manifest.json"


def read_manifest(config: PerceptronConfig) -> dict:
    path = _manifest_path(config)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"splits": {}}


def _write_manifest(config: PerceptronConfig, manifest: dict) -> None:
    path = _manifest_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(path)


def generate_split(config: PerceptronConfig, environment: str, split: Split | str, *,
                   database: PerceptronDatabase | None = None, progress: ProgressCallback | None = None,
                   force: bool = False) -> SequenceArrays:
    split = Split(split)
    path = split_path(config, environment, split)
    count = split_count(config, split)
    if path.is_file() and not force:
        arrays = SequenceArrays.load(path)
        if len(arrays) == count:
            return arrays
    sampler = ScenarioSampler(config)
    specs = [sampler.spec_for_split(environment, split, index) for index in range(count)]
    _, arrays = render_specs(config, specs, database=database, progress=progress,
                             label=f"{environment}/{split.value}")
    arrays.save(path)
    manifest = read_manifest(config)
    manifest["generator_version"] = config.settings.generator_version
    manifest["profile"] = config.settings.run_profile
    manifest["splits"][f"{environment}__{split.value}"] = {
        "environment": environment, "split": split.value, "count": len(arrays), "fingerprint": arrays.fingerprint(),
        "changed_fraction": float(arrays.changed.mean()), "observable_fraction": float(arrays.observable.mean()),
        "created_at": utc_now(),
    }
    _write_manifest(config, manifest)
    LOGGER.info("Generated %s/%s: %d sequences", environment, split.value, len(arrays))
    return arrays


def ensure_datasets(config: PerceptronConfig, *, environments: list[str] | None = None,
                    splits: Iterable[Split] = DATASET_SPLITS, database: PerceptronDatabase | None = None,
                    progress: ProgressCallback | None = None, force: bool = False) -> dict[str, int]:
    counts = {}
    for environment in environments or config.enabled_environments:
        for split in splits:
            arrays = generate_split(config, environment, split, database=database, progress=progress, force=force)
            counts[f"{environment}__{Split(split).value}"] = len(arrays)
    check_no_leakage(config, environments)
    return counts


def load_split(config: PerceptronConfig, split: Split | str, environments: list[str] | None = None) -> SequenceArrays:
    parts = []
    for environment in environments or config.enabled_environments:
        path = split_path(config, environment, split)
        if not path.is_file():
            raise PerceptronError(
                f"Dataset {environment}/{Split(split).value} is missing at {path}. "
                "Generate it first (dashboard: Setup → Generate datasets, or `python -m src.physical_state generate-data`)."
            )
        parts.append(SequenceArrays.load(path))
    return SequenceArrays.concatenate(parts)


def datasets_ready(config: PerceptronConfig, environments: list[str] | None = None) -> bool:
    return all(split_path(config, env, split).is_file()
               for env in environments or config.enabled_environments for split in DATASET_SPLITS)


def check_no_leakage(config: PerceptronConfig, environments: list[str] | None = None,
                     extra: SequenceArrays | None = None) -> None:
    """Raise LeakageError if any rendering (by ID or by pixel content) appears in more than one split."""
    seen_ids: dict[str, str] = {}
    seen_content: dict[str, str] = {}
    sources = []
    for environment in environments or config.enabled_environments:
        for split in DATASET_SPLITS:
            path = split_path(config, environment, split)
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    sources.append((f"{environment}/{split.value}", data["sample_ids"], data["content_sha256"]))
    if extra is not None:
        sources.append(("extra", extra.sample_ids, extra.content_sha256))
    for name, ids, contents in sources:
        for sample_id, content in zip(ids.tolist(), contents.tolist()):
            for table, key in ((seen_ids, sample_id), (seen_content, content)):
                if key in table and table[key] != name:
                    raise LeakageError(f"{key[:24]} appears in both {table[key]} and {name}")
                table[key] = name


def arrays_from_records(config: PerceptronConfig, records: list[SampleRecord], *, verify: bool = True
                        ) -> SequenceArrays:
    """Re-render stored samples from their specs; with ``verify`` the pixels must hash identically."""
    rendered, arrays = render_specs(config, [record.spec for record in records])
    if verify:
        for record, sample in zip(records, rendered):
            if record.content_sha256 and record.content_sha256 != sample.content_sha256:
                raise PerceptronError(f"Sample {record.sample_id} did not re-render identically")
    return arrays


def defect_names() -> list[str]:
    return [d.value for d in DEFECT_TYPES]
