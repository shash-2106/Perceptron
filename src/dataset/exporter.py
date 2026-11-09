
"""Export curated dataset splits into the YOLO object-detection format.

The exporter:
- Copies images into train/val/test directories.
- Converts complete ground-truth XYXY boxes into normalized YOLO labels.
- Uses an explicit, contiguous class-name mapping.
- Writes dataset.yaml and a traceability manifest.json.
- Builds the export in a temporary directory before publishing it.
- Never exports model predictions as training labels.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Mapping, Tuple

from PIL import Image

from .splitter import DatasetSplit


class DatasetExportError(ValueError):
    """Raised when a YOLO dataset cannot be exported safely."""


@dataclass(frozen=True)
class DatasetExportResult:
    """Paths and counts returned after a successful export."""

    output_dir: Path
    yaml_path: Path
    manifest_path: Path
    sample_counts: Dict[str, int]
    annotation_counts: Dict[str, int]


class YOLODatasetExporter:
    """Export a DatasetSplit into a portable YOLO dataset."""

    SPLITS = ("train", "validation", "test")

    IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
    }

    def __init__(self, decimals: int = 6) -> None:
        if isinstance(decimals, bool) or not isinstance(decimals, int):
            raise DatasetExportError("decimals must be an integer.")

        if not 1 <= decimals <= 12:
            raise DatasetExportError("decimals must be between 1 and 12.")

        self.decimals = decimals

    @staticmethod
    def _validate_class_names(
        class_names: Mapping[int, str],
    ) -> Dict[int, str]:
        """Validate a contiguous zero-indexed source class mapping."""

        if not isinstance(class_names, Mapping) or not class_names:
            raise DatasetExportError(
                "class_names must be a non-empty mapping of class IDs to names."
            )

        normalized: Dict[int, str] = {}

        for class_id, class_name in class_names.items():
            if isinstance(class_id, bool) or not isinstance(class_id, int):
                raise DatasetExportError(
                    "Class IDs must be integers."
                )

            if class_id < 0:
                raise DatasetExportError(
                    "Class IDs cannot be negative."
                )

            if not isinstance(class_name, str) or not class_name.strip():
                raise DatasetExportError(
                    f"Class name for ID {class_id} must be a non-empty string."
                )

            normalized[class_id] = class_name.strip()

        expected_ids = list(range(len(normalized)))

        if sorted(normalized) != expected_ids:
            raise DatasetExportError(
                "Class IDs must be contiguous and zero-indexed: "
                "0, 1, 2, ..."
            )

        if len(set(normalized.values())) != len(normalized):
            raise DatasetExportError(
                "Class names must be unique."
            )

        return dict(sorted(normalized.items()))

    @staticmethod
    def _extract_class_id(annotation: Dict[str, Any]) -> int:
        value = annotation.get(
            "class_id",
            annotation.get("class"),
        )

        if isinstance(value, bool):
            raise DatasetExportError("Boolean class IDs are invalid.")

        if isinstance(value, int):
            return value

        if isinstance(value, str):
            try:
                return int(value)
            except ValueError as exc:
                raise DatasetExportError(
                    f"Invalid class ID: {value!r}"
                ) from exc

        raise DatasetExportError(
            f"Missing or invalid class ID in annotation: {annotation!r}"
        )

    def _convert_box(
        self,
        bbox: Any,
        image_width: int,
        image_height: int,
    ) -> Tuple[float, float, float, float]:
        """Convert absolute XYXY coordinates into normalized YOLO XYWH."""

        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise DatasetExportError(
                "Every ground-truth box must contain four XYXY coordinates."
            )

        try:
            x1, y1, x2, y2 = (float(value) for value in bbox)
        except (TypeError, ValueError) as exc:
            raise DatasetExportError(
                f"Bounding box contains non-numeric coordinates: {bbox!r}"
            ) from exc

        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            raise DatasetExportError(
                f"Bounding box contains non-finite coordinates: {bbox!r}"
            )

        if not (
            0 <= x1 < x2 <= image_width
            and 0 <= y1 < y2 <= image_height
        ):
            raise DatasetExportError(
                f"Bounding box {bbox!r} is invalid or outside "
                f"image dimensions {image_width}x{image_height}."
            )

        box_width = x2 - x1
        box_height = y2 - y1

        center_x = (x1 + x2) / 2.0 / image_width
        center_y = (y1 + y2) / 2.0 / image_height
        normalized_width = box_width / image_width
        normalized_height = box_height / image_height

        return (
            center_x,
            center_y,
            normalized_width,
            normalized_height,
        )

    def _build_label_lines(
        self,
        case: Any,
        image_width: int,
        image_height: int,
        class_names: Dict[int, str],
    ) -> List[str]:
        """Build YOLO labels from ground truth only."""

        annotation = getattr(case, "annotation", None)

        if not isinstance(annotation, dict):
            raise DatasetExportError(
                f"Case {case.case_id!r} has no valid annotation payload."
            )

        ground_truth = annotation.get("ground_truth")

        if not isinstance(ground_truth, list):
            raise DatasetExportError(
                f"Case {case.case_id!r} has no ground_truth list."
            )

        lines = []

        for index, item in enumerate(ground_truth):
            if not isinstance(item, dict):
                raise DatasetExportError(
                    f"Ground-truth item {index} in case "
                    f"{case.case_id!r} is not a dictionary."
                )

            class_id = self._extract_class_id(item)

            if class_id not in class_names:
                raise DatasetExportError(
                    f"Class ID {class_id} in case {case.case_id!r} "
                    "is missing from class_names."
                )

            bbox = item.get("bbox_xyxy")

            cx, cy, width, height = self._convert_box(
                bbox,
                image_width,
                image_height,
            )

            lines.append(
                f"{class_id} "
                f"{cx:.{self.decimals}f} "
                f"{cy:.{self.decimals}f} "
                f"{width:.{self.decimals}f} "
                f"{height:.{self.decimals}f}"
            )

        return lines

    @staticmethod
    def _validate_case(case: Any) -> Tuple[Path, str]:
        case_id = getattr(case, "case_id", None)

        if not isinstance(case_id, str) or not case_id.strip():
            raise DatasetExportError(
                "Every exported case must have a non-empty case_id."
            )

        image_path = Path(getattr(case, "image_path", "")).expanduser()

        if not image_path.is_file():
            raise DatasetExportError(
                f"Image for case {case_id!r} does not exist: {image_path}"
            )

        if image_path.suffix.lower() not in YOLODatasetExporter.IMAGE_EXTENSIONS:
            raise DatasetExportError(
                f"Unsupported image extension for case {case_id!r}: "
                f"{image_path.suffix!r}"
            )

        image_hash = getattr(case, "image_sha256", None)

        if not isinstance(image_hash, str) or not image_hash.strip():
            raise DatasetExportError(
                f"Case {case_id!r} has no valid image SHA-256."
            )

        return image_path, image_hash

    def export(
        self,
        dataset_split: DatasetSplit,
        output_dir: str | Path,
        class_names: Mapping[int, str],
    ) -> DatasetExportResult:
        """Export a DatasetSplit into a new YOLO dataset directory.

        Existing output directories are never overwritten.
        """

        if not isinstance(dataset_split, DatasetSplit):
            raise DatasetExportError(
                "dataset_split must be a DatasetSplit instance."
            )

        normalized_names = self._validate_class_names(class_names)

        destination = Path(output_dir).expanduser().resolve()

        if destination.exists():
            raise FileExistsError(
                f"Export destination already exists: {destination}. "
                "Choose a new directory; existing exports are not overwritten."
            )

        destination.parent.mkdir(parents=True, exist_ok=True)

        split_records = {
            "train": list(dataset_split.train),
            "validation": list(dataset_split.validation),
            "test": list(dataset_split.test),
        }

        all_case_ids = []

        for records in split_records.values():
            all_case_ids.extend(
                getattr(case, "case_id", None)
                for case in records
            )

        if any(not isinstance(case_id, str) for case_id in all_case_ids):
            raise DatasetExportError("A case has an invalid case ID.")

        if len(all_case_ids) != len(set(all_case_ids)):
            raise DatasetExportError(
                "A case appears more than once in the dataset split."
            )

        temp_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.tmp-",
                dir=str(destination.parent),
            )
        )

        sample_counts: Dict[str, int] = {}
        annotation_counts: Dict[str, int] = {}
        manifest_records: List[Dict[str, Any]] = []

        split_directory_names = {
            "train": "train",
            "validation": "val",
            "test": "test",
        }

        try:
            for split_name, records in split_records.items():
                directory_name = split_directory_names[split_name]

                image_dir = (
                    temp_dir / "images" / directory_name
                )
                label_dir = (
                    temp_dir / "labels" / directory_name
                )

                image_dir.mkdir(parents=True, exist_ok=True)
                label_dir.mkdir(parents=True, exist_ok=True)

                sample_counts[split_name] = len(records)
                annotation_counts[split_name] = 0

                for case in records:
                    image_path, image_hash = self._validate_case(case)

                    image_name = (
                        f"{case.case_id}{image_path.suffix.lower()}"
                    )

                    label_name = f"{case.case_id}.txt"

                    target_image = image_dir / image_name
                    target_label = label_dir / label_name

                    try:
                        with Image.open(image_path) as image:
                            image_width, image_height = image.size
                            image.verify()

                        if image_width <= 0 or image_height <= 0:
                            raise DatasetExportError(
                                f"Invalid image dimensions for {case.case_id!r}."
                            )

                    except DatasetExportError:
                        raise
                    except Exception as exc:
                        raise DatasetExportError(
                            f"Could not read image for case "
                            f"{case.case_id!r}: {exc}"
                        ) from exc

                    label_lines = self._build_label_lines(
                        case,
                        image_width,
                        image_height,
                        normalized_names,
                    )

                    shutil.copy2(image_path, target_image)

                    target_label.write_text(
                        "\n".join(label_lines)
                        + ("\n" if label_lines else ""),
                        encoding="utf-8",
                    )

                    annotation_counts[split_name] += len(label_lines)

                    manifest_records.append({
                        "case_id": case.case_id,
                        "image_id": getattr(case, "image_id", None),
                        "domain": getattr(case, "domain", None),
                        "split": split_name,
                        "image": (
                            f"images/{directory_name}/{image_name}"
                        ),
                        "label": (
                            f"labels/{directory_name}/{label_name}"
                        ),
                        "image_sha256": image_hash,
                        "image_width": image_width,
                        "image_height": image_height,
                        "object_count": len(label_lines),
                        "failure_types": list(
                            getattr(case, "failure_types", []) or []
                        ),
                        "model_version": getattr(
                            case, "model_version", None
                        ),
                        "tags": list(getattr(case, "tags", []) or []),
                        "created_at": getattr(case, "created_at", None),
                    })

            # JSON is valid YAML 1.2, so this avoids an additional
            # PyYAML dependency while remaining readable by YAML parsers.
            yaml_payload = {
                "path": str(destination),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": len(normalized_names),
                "names": [
                    normalized_names[index]
                    for index in range(len(normalized_names))
                ],
            }

            (temp_dir / "dataset.yaml").write_text(
                json.dumps(
                    yaml_payload,
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            manifest = {
                "schema_version": 1,
                "format": "YOLO",
                "coordinate_format": "normalized_xywh",
                "source_coordinate_format": "absolute_xyxy",
                "labels_source": "ground_truth_only",
                "class_names": {
                    str(class_id): class_name
                    for class_id, class_name in normalized_names.items()
                },
                "sample_counts": sample_counts,
                "annotation_counts": annotation_counts,
                "records": manifest_records,
            }

            (temp_dir / "manifest.json").write_text(
                json.dumps(
                    manifest,
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            # Publish only after all files have been written successfully.
            os.replace(temp_dir, destination)

        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise

        return DatasetExportResult(
            output_dir=destination,
            yaml_path=destination / "dataset.yaml",
            manifest_path=destination / "manifest.json",
            sample_counts=sample_counts,
            annotation_counts=annotation_counts,
        )
