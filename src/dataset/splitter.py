
"""Duplicate-aware, reproducible dataset splitting.

The splitter:
- Keeps records with identical image SHA-256 hashes in the same partition.
- Uses a deterministic seed for reproducibility.
- Attempts to preserve requested partition ratios.
- Attempts to distribute multi-label failure types across partitions.
- Reports split statistics and exact-hash leakage checks.

Note:
SHA-256 grouping prevents exact-image leakage. It does not detect
near-duplicates, resized/cropped copies, or adjacent video frames.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Dict, List, Sequence, Set

from src.storage.models import HardCaseRecord

from .models import DatasetSelection


class DatasetSplitError(ValueError):
    """Raised when a dataset cannot be split safely."""


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for train/validation/test splitting."""

    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    random_seed: int = 42

    def __post_init__(self) -> None:
        ratios = {
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
        }

        for name, value in ratios.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise DatasetSplitError(f"{name} must be numeric.")

            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise DatasetSplitError(f"{name} must be between 0 and 1.")

        if self.train_ratio <= 0:
            raise DatasetSplitError("train_ratio must be greater than zero.")

        ratio_sum = (
            self.train_ratio
            + self.validation_ratio
            + self.test_ratio
        )

        if not math.isclose(ratio_sum, 1.0, abs_tol=1e-8):
            raise DatasetSplitError(
                "Train, validation, and test ratios must sum to 1."
            )

        if isinstance(self.random_seed, bool) or not isinstance(
            self.random_seed, int
        ):
            raise DatasetSplitError("random_seed must be an integer.")


@dataclass
class DatasetSplit:
    """The resulting dataset partitions and their diagnostics."""

    train: List[HardCaseRecord]
    validation: List[HardCaseRecord]
    test: List[HardCaseRecord]
    config: SplitConfig
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_samples(self) -> int:
        return len(self.train) + len(self.validation) + len(self.test)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": asdict(self.config),
            "sample_counts": {
                "train": len(self.train),
                "validation": len(self.validation),
                "test": len(self.test),
            },
            "case_ids": {
                "train": [case.case_id for case in self.train],
                "validation": [
                    case.case_id for case in self.validation
                ],
                "test": [case.case_id for case in self.test],
            },
            "diagnostics": self.diagnostics,
        }


class DatasetSplitter:
    """Split curated hard cases without exact-image leakage."""

    SPLITS = ("train", "validation", "test")

    def __init__(self, config: SplitConfig | None = None) -> None:
        self.config = config or SplitConfig()

    @staticmethod
    def _get_case_id(case: HardCaseRecord) -> str:
        case_id = getattr(case, "case_id", None)

        if not isinstance(case_id, str) or not case_id.strip():
            raise DatasetSplitError(
                "Every case must have a non-empty case_id."
            )

        return case_id

    @staticmethod
    def _get_image_hash(case: HardCaseRecord) -> str:
        image_hash = getattr(case, "image_sha256", None)

        if not isinstance(image_hash, str) or not image_hash.strip():
            raise DatasetSplitError(
                f"Case {case.case_id!r} has no valid image_sha256."
            )

        return image_hash.strip()

    @staticmethod
    def _get_failure_types(case: HardCaseRecord) -> Set[str]:
        failure_types = getattr(case, "failure_types", None)

        if not failure_types:
            annotation = getattr(case, "annotation", None)

            if isinstance(annotation, dict):
                failure_types = (
                    annotation.get("failure_types")
                    or annotation.get("confirmed_failures")
                )

        if not isinstance(failure_types, (list, tuple, set)):
            raise DatasetSplitError(
                f"Case {case.case_id!r} has invalid failure_types."
            )

        labels = {
            str(label).strip()
            for label in failure_types
            if isinstance(label, str) and label.strip()
        }

        if not labels:
            raise DatasetSplitError(
                f"Case {case.case_id!r} has no valid failure types."
            )

        return labels

    def split(self, selection: DatasetSelection) -> DatasetSplit:
        """Split a DatasetSelection into three leakage-safe partitions."""

        if not isinstance(selection, DatasetSelection):
            raise DatasetSplitError(
                "selection must be a DatasetSelection instance."
            )

        cases = list(selection.cases)

        if not cases:
            raise DatasetSplitError(
                "Cannot split an empty dataset selection."
            )

        case_ids = [self._get_case_id(case) for case in cases]

        if len(case_ids) != len(set(case_ids)):
            raise DatasetSplitError(
                "Dataset selection contains duplicate case IDs."
            )

        # Group records by exact image hash. A group is indivisible.
        groups_by_hash: Dict[str, Dict[str, Any]] = {}

        for case in cases:
            image_hash = self._get_image_hash(case)
            labels = self._get_failure_types(case)

            if image_hash not in groups_by_hash:
                groups_by_hash[image_hash] = {
                    "image_hash": image_hash,
                    "cases": [],
                    "labels": set(),
                    "size": 0,
                }

            group = groups_by_hash[image_hash]
            group["cases"].append(case)
            group["labels"].update(labels)
            group["size"] += 1

        groups = list(groups_by_hash.values())

        assignments = self._assign_groups(groups)

        partitions: Dict[str, List[HardCaseRecord]] = {
            name: [] for name in self.SPLITS
        }

        hash_assignments: Dict[str, str] = {}

        for group, split_name in zip(groups, assignments):
            hash_assignments[group["image_hash"]] = split_name
            partitions[split_name].extend(group["cases"])

        # Stable ordering makes the serialized result easy to compare.
        for partition in partitions.values():
            partition.sort(key=lambda case: case.case_id)

        self._validate_split(
            original_cases=cases,
            partitions=partitions,
            hash_assignments=hash_assignments,
        )

        diagnostics = self._build_diagnostics(
            groups=groups,
            partitions=partitions,
            hash_assignments=hash_assignments,
            total_records=len(cases),
        )

        return DatasetSplit(
            train=partitions["train"],
            validation=partitions["validation"],
            test=partitions["test"],
            config=self.config,
            diagnostics=diagnostics,
        )

    def _assign_groups(
        self,
        group_data: Sequence[Dict[str, Any]],
    ) -> List[str]:
        """Assign indivisible image groups using a global greedy objective.

        The objective considers:
        1. Overall partition-size deviation from target ratios.
        2. Per-failure-type distribution deviation from target ratios.

        Groups containing rare labels are considered earlier.
        """

        rng = random.Random(self.config.random_seed)

        ratios = {
            "train": self.config.train_ratio,
            "validation": self.config.validation_ratio,
            "test": self.config.test_ratio,
        }

        active_splits = [
            name
            for name in self.SPLITS
            if ratios[name] > 0
        ]

        total_samples = sum(
            group["size"] for group in group_data
        )

        all_labels: Set[str] = set()

        total_label_counts: Counter = Counter()

        for group in group_data:
            all_labels.update(group["labels"])

            for label in group["labels"]:
                total_label_counts[label] += group["size"]

        target_sizes = {
            split_name: total_samples * ratios[split_name]
            for split_name in active_splits
        }

        target_labels = {
            split_name: {
                label: total_label_counts[label] * ratios[split_name]
                for label in all_labels
            }
            for split_name in active_splits
        }

        current_sizes: Counter = Counter()

        current_labels = {
            split_name: Counter()
            for split_name in active_splits
        }

        # Shuffle first so equal-priority groups are seed-dependent.
        shuffled_groups = list(group_data)
        rng.shuffle(shuffled_groups)

        # Rare-label groups are more informative and should be placed first.
        shuffled_groups.sort(
            key=lambda group: (
                -sum(
                    1.0 / total_label_counts[label]
                    for label in group["labels"]
                ),
                -group["size"],
            )
        )

        def objective(
            candidate_split: str,
            group: Dict[str, Any],
        ) -> float:
            """Calculate the global objective after a hypothetical assignment."""

            size_error = 0.0

            for split_name in active_splits:
                proposed_size = current_sizes[split_name]

                if split_name == candidate_split:
                    proposed_size += group["size"]

                difference = proposed_size - target_sizes[split_name]
                size_error += difference ** 2

            size_error /= max(total_samples ** 2, 1)

            label_error = 0.0

            for label in all_labels:
                label_total = max(total_label_counts[label], 1)

                for split_name in active_splits:
                    proposed_count = current_labels[split_name][label]

                    if (
                        split_name == candidate_split
                        and label in group["labels"]
                    ):
                        proposed_count += group["size"]

                    difference = (
                        proposed_count
                        - target_labels[split_name][label]
                    )

                    label_error += (
                        difference ** 2
                        / label_total ** 2
                    )

            # Size is the primary objective. Label balance is a secondary
            # objective; it must not overwhelm the requested split ratios.
            return size_error + 0.25 * label_error

        assignments_by_hash: Dict[str, str] = {}

        for group in shuffled_groups:
            candidate_splits = list(active_splits)
            rng.shuffle(candidate_splits)

            best_split = None
            best_cost = float("inf")

            for split_name in candidate_splits:
                cost = objective(split_name, group)

                # Stable seeded tie-breaking.
                cost += rng.random() * 1e-12

                if cost < best_cost:
                    best_cost = cost
                    best_split = split_name

            if best_split is None:
                raise DatasetSplitError(
                    "Unable to assign an image group to a split."
                )

            assignments_by_hash[group["image_hash"]] = best_split

            current_sizes[best_split] += group["size"]

            for label in group["labels"]:
                current_labels[best_split][label] += group["size"]

        # Return assignments in the original group_data order.
        return [
            assignments_by_hash[group["image_hash"]]
            for group in group_data
        ]

    def _validate_split(
        self,
        original_cases: Sequence[HardCaseRecord],
        partitions: Dict[str, List[HardCaseRecord]],
        hash_assignments: Dict[str, str],
    ) -> None:
        """Ensure no records are lost, duplicated, or hash-leaked."""

        original_ids = [
            self._get_case_id(case)
            for case in original_cases
        ]

        assigned_ids = []

        for partition in partitions.values():
            assigned_ids.extend(
                self._get_case_id(case)
                for case in partition
            )

        if len(assigned_ids) != len(original_ids):
            raise DatasetSplitError(
                "Split validation failed: sample count changed."
            )

        if set(assigned_ids) != set(original_ids):
            raise DatasetSplitError(
                "Split validation failed: cases were lost or introduced."
            )

        if len(assigned_ids) != len(set(assigned_ids)):
            raise DatasetSplitError(
                "Split validation failed: a case appears more than once."
            )

        # Reconstruct hash -> partition membership from the records.
        hash_partitions: Dict[str, Set[str]] = {}

        for split_name, partition in partitions.items():
            for case in partition:
                image_hash = self._get_image_hash(case)

                hash_partitions.setdefault(
                    image_hash, set()
                ).add(split_name)

        leaked_hashes = [
            image_hash
            for image_hash, split_names in hash_partitions.items()
            if len(split_names) > 1
        ]

        if leaked_hashes:
            raise DatasetSplitError(
                "Split validation failed: identical images cross partitions."
            )

        if set(hash_assignments) != set(hash_partitions):
            raise DatasetSplitError(
                "Split validation failed: image hash assignments differ."
            )

    def _build_diagnostics(
        self,
        groups: Sequence[Dict[str, Any]],
        partitions: Dict[str, List[HardCaseRecord]],
        hash_assignments: Dict[str, str],
        total_records: int,
    ) -> Dict[str, Any]:
        """Build human-readable statistics for the resulting split."""

        sample_counts = {
            name: len(partitions[name])
            for name in self.SPLITS
        }

        group_counts = {
            name: sum(
                1
                for split_name in hash_assignments.values()
                if split_name == name
            )
            for name in self.SPLITS
        }

        actual_ratios = {
            name: (
                sample_counts[name] / total_records
                if total_records
                else 0.0
            )
            for name in self.SPLITS
        }

        failure_distribution: Dict[str, Dict[str, int]] = {}

        for split_name, partition in partitions.items():
            counts: Counter = Counter()

            for case in partition:
                counts.update(self._get_failure_types(case))

            failure_distribution[split_name] = dict(
                sorted(counts.items())
            )

        all_labels = set()

        for group in groups:
            all_labels.update(group["labels"])

        warnings = []

        for split_name in self.SPLITS:
            if (
                getattr(self.config, f"{split_name}_ratio") > 0
                and sample_counts[split_name] == 0
            ):
                warnings.append(
                    f"{split_name} partition is empty."
                )

        for label in sorted(all_labels):
            missing_splits = [
                split_name
                for split_name in self.SPLITS
                if (
                    getattr(self.config, f"{split_name}_ratio") > 0
                    and failure_distribution[split_name].get(label, 0) == 0
                )
            ]

            if missing_splits:
                warnings.append(
                    f"Failure type {label!r} is absent from: "
                    + ", ".join(missing_splits)
                )

        unique_images = len(groups)
        duplicate_groups = sum(
            1 for group in groups if group["size"] > 1
        )
        duplicate_records = total_records - unique_images

        return {
            "total_samples": total_records,
            "total_unique_images": unique_images,
            "total_duplicate_groups": duplicate_groups,
            "duplicate_records": duplicate_records,
            "split_group_counts": group_counts,
            "sample_counts": sample_counts,
            "actual_ratios": actual_ratios,
            "failure_type_distribution": failure_distribution,
            "leakage_check": "passed",
            "leakage_scope": "exact_sha256",
            "warnings": warnings,
        }
