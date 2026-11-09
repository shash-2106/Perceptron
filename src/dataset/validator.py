
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "error"
    path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetValidationReport:
    dataset_dir: str
    is_valid: bool = False
    errors: List[ValidationIssue] = field(default_factory=list)
    warnings: List[ValidationIssue] = field(default_factory=list)
    sample_counts: Dict[str, int] = field(default_factory=dict)
    annotation_counts: Dict[str, int] = field(default_factory=dict)
    checked_images: int = 0
    checked_labels: int = 0
    checked_annotations: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_dir": self.dataset_dir,
            "is_valid": self.is_valid,
            "summary": {
                "error_count": len(self.errors),
                "warning_count": len(self.warnings),
                "checked_images": self.checked_images,
                "checked_labels": self.checked_labels,
                "checked_annotations": self.checked_annotations,
            },
            "sample_counts": self.sample_counts,
            "annotation_counts": self.annotation_counts,
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
        }


class YOLODatasetValidator:
    """Independently validate an exported YOLO dataset."""

    SPLITS = {
        "train": "train",
        "validation": "val",
        "test": "test",
    }

    IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".bmp",
        ".webp", ".tif", ".tiff",
    }

    def __init__(self, coordinate_tolerance: float = 1e-6):
        if (
            isinstance(coordinate_tolerance, bool)
            or not isinstance(coordinate_tolerance, (int, float))
            or not math.isfinite(coordinate_tolerance)
            or coordinate_tolerance < 0
        ):
            raise ValueError(
                "coordinate_tolerance must be a finite, non-negative number."
            )

        self.coordinate_tolerance = float(coordinate_tolerance)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    @staticmethod
    def _safe_resolve(root: Path, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError("Manifest path must be a non-empty string.")

        candidate = Path(relative_path)

        if candidate.is_absolute():
            raise ValueError("Absolute paths are not allowed in the manifest.")

        resolved_root = root.resolve()
        resolved_path = (resolved_root / candidate).resolve()

        try:
            resolved_path.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError("Manifest path escapes the dataset directory.") from exc

        return resolved_path

    @staticmethod
    def _load_json(path: Path, description: str) -> Any:
        try:
            with path.open("r", encoding="utf-8") as file:
                return json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read {description}: {exc}") from exc

    @staticmethod
    def _validate_class_names(names: Any, nc: Any) -> List[str]:
        if not isinstance(names, list) or not names:
            raise ValueError("Class names must be a non-empty list.")

        if isinstance(nc, bool) or not isinstance(nc, int):
            raise ValueError("'nc' must be an integer.")

        if nc != len(names):
            raise ValueError(
                f"'nc' is {nc}, but {len(names)} class names were provided."
            )

        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Every class name must be a non-empty string.")

        if len(set(names)) != len(names):
            raise ValueError("Class names must be unique.")

        return names

    def _validate_label_file(
        self,
        label_path: Path,
        class_count: int,
        report: DatasetValidationReport,
    ) -> int:
        """Validate YOLO label rows and return the object count."""

        try:
            content = label_path.read_text(encoding="utf-8")
        except OSError as exc:
            report.errors.append(
                ValidationIssue(
                    code="LABEL_READ_ERROR",
                    message=str(exc),
                    path=str(label_path),
                )
            )
            return 0

        object_count = 0

        for line_number, raw_line in enumerate(content.splitlines(), start=1):
            line = raw_line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:
                report.errors.append(
                    ValidationIssue(
                        code="INVALID_LABEL_FORMAT",
                        message=(
                            f"Expected 5 values, found {len(parts)} "
                            f"on line {line_number}."
                        ),
                        path=str(label_path),
                    )
                )
                continue

            try:
                class_value = float(parts[0])
                coordinates = [float(value) for value in parts[1:]]
            except ValueError:
                report.errors.append(
                    ValidationIssue(
                        code="NON_NUMERIC_LABEL",
                        message=f"Non-numeric value on line {line_number}.",
                        path=str(label_path),
                    )
                )
                continue

            if (
                not math.isfinite(class_value)
                or not class_value.is_integer()
                or class_value < 0
                or class_value >= class_count
            ):
                report.errors.append(
                    ValidationIssue(
                        code="INVALID_CLASS_ID",
                        message=(
                            f"Class ID {parts[0]!r} is invalid on "
                            f"line {line_number}; expected an integer "
                            f"between 0 and {class_count - 1}."
                        ),
                        path=str(label_path),
                    )
                )
                continue

            if not all(math.isfinite(value) for value in coordinates):
                report.errors.append(
                    ValidationIssue(
                        code="NON_FINITE_COORDINATE",
                        message=f"Non-finite coordinate on line {line_number}.",
                        path=str(label_path),
                    )
                )
                continue

            x_center, y_center, width, height = coordinates
            tolerance = self.coordinate_tolerance

            if width <= 0 or height <= 0:
                report.errors.append(
                    ValidationIssue(
                        code="NON_POSITIVE_BOX_SIZE",
                        message=(
                            f"Bounding-box width and height must be positive "
                            f"on line {line_number}."
                        ),
                        path=str(label_path),
                    )
                )
                continue

            if any(
                value < -tolerance or value > 1 + tolerance
                for value in coordinates
            ):
                report.errors.append(
                    ValidationIssue(
                        code="COORDINATE_OUT_OF_RANGE",
                        message=(
                            f"Normalized coordinates must be in [0, 1] "
                            f"on line {line_number}."
                        ),
                        path=str(label_path),
                    )
                )
                continue

            x_min = x_center - width / 2
            x_max = x_center + width / 2
            y_min = y_center - height / 2
            y_max = y_center + height / 2

            if (
                x_min < -tolerance
                or y_min < -tolerance
                or x_max > 1 + tolerance
                or y_max > 1 + tolerance
            ):
                report.errors.append(
                    ValidationIssue(
                        code="BOX_OUTSIDE_IMAGE",
                        message=(
                            f"Bounding box extends outside the image "
                            f"on line {line_number}."
                        ),
                        path=str(label_path),
                    )
                )
                continue

            object_count += 1
            report.checked_annotations += 1

        report.checked_labels += 1
        return object_count

    def validate(self, dataset_dir: str | Path) -> DatasetValidationReport:
        root = Path(dataset_dir).expanduser().resolve()
        report = DatasetValidationReport(dataset_dir=str(root))

        if not root.exists() or not root.is_dir():
            report.errors.append(
                ValidationIssue(
                    code="DATASET_DIRECTORY_MISSING",
                    message="Dataset directory does not exist or is not a directory.",
                    path=str(root),
                )
            )
            return report

        yaml_path = root / "dataset.yaml"
        manifest_path = root / "manifest.json"

        if not yaml_path.is_file():
            report.errors.append(
                ValidationIssue(
                    code="DATASET_CONFIG_MISSING",
                    message="dataset.yaml is missing.",
                    path=str(yaml_path),
                )
            )
            return report

        if not manifest_path.is_file():
            report.errors.append(
                ValidationIssue(
                    code="MANIFEST_MISSING",
                    message="manifest.json is missing.",
                    path=str(manifest_path),
                )
            )
            return report

        try:
            config = self._load_json(yaml_path, "dataset.yaml")
        except ValueError as exc:
            report.errors.append(
                ValidationIssue("INVALID_DATASET_CONFIG", str(exc), path=str(yaml_path))
            )
            return report

        try:
            manifest = self._load_json(manifest_path, "manifest.json")
        except ValueError as exc:
            report.errors.append(
                ValidationIssue("INVALID_MANIFEST", str(exc), path=str(manifest_path))
            )
            return report

        if not isinstance(config, dict):
            report.errors.append(
                ValidationIssue(
                    "INVALID_DATASET_CONFIG",
                    "dataset.yaml must contain a JSON/YAML mapping.",
                    path=str(yaml_path),
                )
            )
            return report

        if not isinstance(manifest, dict):
            report.errors.append(
                ValidationIssue(
                    "INVALID_MANIFEST",
                    "manifest.json must contain a JSON object.",
                    path=str(manifest_path),
                )
            )
            return report

        if manifest.get("format") != "YOLO":
            report.errors.append(
                ValidationIssue(
                    "UNSUPPORTED_FORMAT",
                    "Manifest format must be 'YOLO'.",
                    path=str(manifest_path),
                )
            )

        if manifest.get("coordinate_format") != "normalized_xywh":
            report.errors.append(
                ValidationIssue(
                    "UNSUPPORTED_COORDINATE_FORMAT",
                    "Expected coordinate_format='normalized_xywh'.",
                    path=str(manifest_path),
                )
            )

        if manifest.get("labels_source") != "ground_truth_only":
            report.errors.append(
                ValidationIssue(
                    "INVALID_LABEL_SOURCE",
                    "Expected labels_source='ground_truth_only'.",
                    path=str(manifest_path),
                )
            )

        try:
            class_names = self._validate_class_names(
                config.get("names"),
                config.get("nc"),
            )
        except ValueError as exc:
            report.errors.append(
                ValidationIssue("INVALID_CLASS_MAPPING", str(exc), path=str(yaml_path))
            )
            return report

        if manifest.get("class_names") != {
            str(index): name for index, name in enumerate(class_names)
        } and manifest.get("class_names") != {
            index: name for index, name in enumerate(class_names)
        }:
            report.errors.append(
                ValidationIssue(
                    "CLASS_MAPPING_MISMATCH",
                    "Manifest class_names do not match dataset.yaml.",
                    path=str(manifest_path),
                )
            )

        class_count = len(class_names)

        expected_config_paths = {
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
        }

        for key, expected in expected_config_paths.items():
            if config.get(key) != expected:
                report.errors.append(
                    ValidationIssue(
                        "INVALID_SPLIT_PATH",
                        f"Expected '{key}' to be '{expected}'.",
                        path=str(yaml_path),
                    )
                )

        for directory in (
            root / "images",
            root / "labels",
            root / "images" / "train",
            root / "images" / "val",
            root / "images" / "test",
            root / "labels" / "train",
            root / "labels" / "val",
            root / "labels" / "test",
        ):
            if not directory.is_dir():
                report.errors.append(
                    ValidationIssue(
                        "SPLIT_DIRECTORY_MISSING",
                        "Required dataset directory is missing.",
                        path=str(directory),
                    )
                )

        records = manifest.get("records")

        if not isinstance(records, list):
            report.errors.append(
                ValidationIssue(
                    "INVALID_MANIFEST_RECORDS",
                    "Manifest records must be a list.",
                    path=str(manifest_path),
                )
            )
            return report

        seen_case_ids: Set[str] = set()
        expected_images: Set[Path] = set()
        expected_labels: Set[Path] = set()
        hashes_by_split: Dict[str, Set[str]] = {
            split: set() for split in self.SPLITS
        }

        observed_samples = {split: 0 for split in self.SPLITS}
        observed_annotations = {split: 0 for split in self.SPLITS}

        for index, record in enumerate(records):
            record_path = f"manifest.json:records[{index}]"

            if not isinstance(record, dict):
                report.errors.append(
                    ValidationIssue(
                        "INVALID_MANIFEST_RECORD",
                        "Each manifest record must be an object.",
                        path=record_path,
                    )
                )
                continue

            case_id = record.get("case_id")

            if not isinstance(case_id, str) or not case_id.strip():
                report.errors.append(
                    ValidationIssue(
                        "INVALID_CASE_ID",
                        "Record has a missing or invalid case_id.",
                        path=record_path,
                    )
                )
                continue

            if case_id in seen_case_ids:
                report.errors.append(
                    ValidationIssue(
                        "DUPLICATE_CASE_ID",
                        f"Duplicate case_id: {case_id}.",
                        path=record_path,
                    )
                )
                continue

            seen_case_ids.add(case_id)

            split = record.get("split")

            if split not in self.SPLITS:
                report.errors.append(
                    ValidationIssue(
                        "INVALID_RECORD_SPLIT",
                        f"Unsupported split value: {split!r}.",
                        path=record_path,
                    )
                )
                continue

            image_hash = record.get("image_sha256")

            if (
                not isinstance(image_hash, str)
                or len(image_hash) != 64
                or any(char not in "0123456789abcdefABCDEF" for char in image_hash)
            ):
                report.errors.append(
                    ValidationIssue(
                        "INVALID_IMAGE_HASH",
                        "Record must contain a valid SHA-256 hex digest.",
                        path=record_path,
                    )
                )
            else:
                hashes_by_split[split].add(image_hash.lower())

            try:
                image_path = self._safe_resolve(root, record.get("image"))
                label_path = self._safe_resolve(root, record.get("label"))
            except (ValueError, TypeError) as exc:
                report.errors.append(
                    ValidationIssue(
                        "INVALID_RECORD_PATH",
                        str(exc),
                        path=record_path,
                    )
                )
                continue

            expected_image_dir = root / "images" / self.SPLITS[split]
            expected_label_dir = root / "labels" / self.SPLITS[split]

            if image_path.parent != expected_image_dir.resolve():
                report.errors.append(
                    ValidationIssue(
                        "IMAGE_IN_WRONG_SPLIT",
                        f"Image path does not belong to the {split} split.",
                        path=str(image_path),
                    )
                )

            if label_path.parent != expected_label_dir.resolve():
                report.errors.append(
                    ValidationIssue(
                        "LABEL_IN_WRONG_SPLIT",
                        f"Label path does not belong to the {split} split.",
                        path=str(label_path),
                    )
                )

            if image_path.suffix.lower() not in self.IMAGE_EXTENSIONS:
                report.errors.append(
                    ValidationIssue(
                        "UNSUPPORTED_IMAGE_EXTENSION",
                        f"Unsupported image extension: {image_path.suffix}.",
                        path=str(image_path),
                    )
                )

            expected_images.add(image_path)
            expected_labels.add(label_path)
            observed_samples[split] += 1

            if not image_path.is_file():
                report.errors.append(
                    ValidationIssue(
                        "IMAGE_MISSING",
                        "Manifest-referenced image does not exist.",
                        path=str(image_path),
                    )
                )
                continue

            try:
                with Image.open(image_path) as image:
                    width, height = image.size
                    image.verify()

                if width <= 0 or height <= 0:
                    raise ValueError("Image has invalid dimensions.")

                report.checked_images += 1

                recorded_width = record.get("image_width")
                recorded_height = record.get("image_height")

                if recorded_width != width or recorded_height != height:
                    report.errors.append(
                        ValidationIssue(
                            "IMAGE_DIMENSION_MISMATCH",
                            (
                                f"Manifest dimensions ({recorded_width}, {recorded_height}) "
                                f"do not match actual dimensions ({width}, {height})."
                            ),
                            path=str(image_path),
                        )
                    )

            except Exception as exc:
                report.errors.append(
                    ValidationIssue(
                        "IMAGE_UNREADABLE",
                        f"Image could not be verified: {exc}",
                        path=str(image_path),
                    )
                )
                continue

            if isinstance(image_hash, str) and len(image_hash) == 64:
                actual_hash = self._sha256(image_path)

                if actual_hash.lower() != image_hash.lower():
                    report.errors.append(
                        ValidationIssue(
                            "IMAGE_HASH_MISMATCH",
                            "Image content does not match the manifest SHA-256.",
                            path=str(image_path),
                        )
                    )

            if not label_path.is_file():
                report.errors.append(
                    ValidationIssue(
                        "LABEL_MISSING",
                        "Manifest-referenced label file does not exist.",
                        path=str(label_path),
                    )
                )
                continue

            object_count = self._validate_label_file(
                label_path,
                class_count,
                report,
            )

            observed_annotations[split] += object_count

            recorded_object_count = record.get("object_count")

            if (
                isinstance(recorded_object_count, bool)
                or not isinstance(recorded_object_count, int)
                or recorded_object_count != object_count
            ):
                report.errors.append(
                    ValidationIssue(
                        "OBJECT_COUNT_MISMATCH",
                        (
                            f"Manifest says {recorded_object_count!r} objects, "
                            f"but the label file contains {object_count} valid objects."
                        ),
                        path=str(label_path),
                    )
                )

        # A matching image hash must not appear in multiple partitions.
        split_names = tuple(self.SPLITS.keys())

        for index, split_a in enumerate(split_names):
            for split_b in split_names[index + 1:]:
                overlap = hashes_by_split[split_a] & hashes_by_split[split_b]

                for image_hash in sorted(overlap):
                    report.errors.append(
                        ValidationIssue(
                            "CROSS_SPLIT_DUPLICATE",
                            (
                                f"Image hash occurs in both {split_a} "
                                f"and {split_b}: {image_hash}."
                            ),
                        )
                    )

        # Compare actual files against manifest-referenced files.
        for split, folder in self.SPLITS.items():
            image_dir = root / "images" / folder
            label_dir = root / "labels" / folder

            if image_dir.is_dir():
                actual_images = {
                    path.resolve()
                    for path in image_dir.iterdir()
                    if path.is_file()
                }

                for path in sorted(actual_images - expected_images):
                    report.errors.append(
                        ValidationIssue(
                            "UNMANIFESTED_IMAGE",
                            "Image exists but is not referenced by the manifest.",
                            path=str(path),
                        )
                    )

            if label_dir.is_dir():
                actual_labels = {
                    path.resolve()
                    for path in label_dir.iterdir()
                    if path.is_file()
                }

                for path in sorted(actual_labels - expected_labels):
                    report.errors.append(
                        ValidationIssue(
                            "UNMANIFESTED_LABEL",
                            "Label exists but is not referenced by the manifest.",
                            path=str(path),
                        )
                    )

        # Verify aggregate counts in the manifest.
        manifest_samples = manifest.get("sample_counts")
        manifest_annotations = manifest.get("annotation_counts")

        for split in self.SPLITS:
            report.sample_counts[split] = observed_samples[split]
            report.annotation_counts[split] = observed_annotations[split]

            if (
                not isinstance(manifest_samples, dict)
                or manifest_samples.get(split) != observed_samples[split]
            ):
                report.errors.append(
                    ValidationIssue(
                        "SAMPLE_COUNT_MISMATCH",
                        (
                            f"Manifest sample count for {split} does not "
                            f"match the number of records."
                        ),
                        path=str(manifest_path),
                    )
                )

            if (
                not isinstance(manifest_annotations, dict)
                or manifest_annotations.get(split) != observed_annotations[split]
            ):
                report.errors.append(
                    ValidationIssue(
                        "ANNOTATION_COUNT_MISMATCH",
                        (
                            f"Manifest annotation count for {split} does not "
                            f"match the exported labels."
                        ),
                        path=str(manifest_path),
                    )
                )

        report.is_valid = len(report.errors) == 0
        return report
