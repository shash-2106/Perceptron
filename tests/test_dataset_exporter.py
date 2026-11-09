
import json
from pathlib import Path

import pytest
from PIL import Image

from src.storage.models import HardCaseRecord
from src.dataset.splitter import DatasetSplit, SplitConfig
from src.dataset.exporter import (
    DatasetExportError,
    YOLODatasetExporter,
)


def make_case(
    tmp_path,
    case_id="case_001",
    ground_truth=None,
    predictions=None,
):
    image_path = tmp_path / f"{case_id}.jpg"
    Image.new("RGB", (100, 80), "white").save(image_path)

    if ground_truth is None:
        ground_truth = [
            {
                "class_id": 0,
                "bbox_xyxy": [10, 20, 50, 60],
            }
        ]

    annotation = {
        "ground_truth": ground_truth,
        "predictions": predictions or [],
    }

    return HardCaseRecord(
        case_id=case_id,
        image_id=f"image_{case_id}",
        domain="PCB",
        status="verified_failure",
        failure_types=["missed_detection"],
        image_path=str(image_path),
        annotation_path="annotation.json",
        image_sha256=f"hash_{case_id}",
        created_at="2026-11-09T00:00:00Z",
        model_version="pcb-yolo-v1",
        tags=["test"],
        metadata={},
        annotation=annotation,
    )


def make_split(train, validation=None, test=None):
    return DatasetSplit(
        train=train,
        validation=validation or [],
        test=test or [],
        config=SplitConfig(),
    )


@pytest.fixture
def exporter():
    return YOLODatasetExporter()


@pytest.fixture
def class_names():
    return {
        0: "component",
        1: "defect",
    }


def test_export_creates_expected_directory_structure(
    tmp_path,
    exporter,
    class_names,
):
    case = make_case(tmp_path)

    output = tmp_path / "exported"

    result = exporter.export(
        make_split([case]),
        output,
        class_names,
    )

    assert result.output_dir.is_dir()

    assert (output / "images" / "train").is_dir()
    assert (output / "images" / "val").is_dir()
    assert (output / "images" / "test").is_dir()

    assert (output / "labels" / "train").is_dir()
    assert (output / "labels" / "val").is_dir()
    assert (output / "labels" / "test").is_dir()

    assert (output / "dataset.yaml").is_file()
    assert (output / "manifest.json").is_file()


def test_xyxy_box_is_converted_to_normalized_yolo_format(
    tmp_path,
    exporter,
    class_names,
):
    case = make_case(tmp_path)

    output = tmp_path / "exported"

    exporter.export(
        make_split([case]),
        output,
        class_names,
    )

    label_path = (
        output / "labels" / "train" / "case_001.txt"
    )

    values = label_path.read_text().strip().split()

    assert values[0] == "0"

    coordinates = [float(value) for value in values[1:]]

    # Image: 100 x 80
    # Box: [10, 20, 50, 60]
    # Center: (30, 40)
    # Width: 40, Height: 40
    assert coordinates == pytest.approx([
        0.30,
        0.50,
        0.40,
        0.50,
    ])


def test_all_ground_truth_objects_are_exported(
    tmp_path,
    exporter,
    class_names,
):
    ground_truth = [
        {
            "class_id": 0,
            "bbox_xyxy": [10, 10, 30, 30],
        },
        {
            "class_id": 1,
            "bbox_xyxy": [40, 20, 80, 60],
        },
    ]

    case = make_case(
        tmp_path,
        ground_truth=ground_truth,
    )

    output = tmp_path / "exported"

    result = exporter.export(
        make_split([case]),
        output,
        class_names,
    )

    label_path = output / "labels" / "train" / "case_001.txt"

    lines = label_path.read_text().strip().splitlines()

    assert len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("1 ")
    assert result.annotation_counts["train"] == 2


def test_predictions_are_not_exported(
    tmp_path,
    exporter,
    class_names,
):
    case = make_case(
        tmp_path,
        ground_truth=[
            {
                "class_id": 0,
                "bbox_xyxy": [10, 10, 30, 30],
            }
        ],
        predictions=[
            {
                "class_id": 1,
                "bbox_xyxy": [40, 40, 70, 70],
            }
        ],
    )

    output = tmp_path / "exported"

    exporter.export(
        make_split([case]),
        output,
        class_names,
    )

    label_path = output / "labels" / "train" / "case_001.txt"

    lines = label_path.read_text().strip().splitlines()

    assert len(lines) == 1
    assert lines[0].startswith("0 ")


def test_empty_ground_truth_creates_empty_label_file(
    tmp_path,
    exporter,
    class_names,
):
    case = make_case(
        tmp_path,
        ground_truth=[],
    )

    output = tmp_path / "exported"

    result = exporter.export(
        make_split([case]),
        output,
        class_names,
    )

    label_path = output / "labels" / "train" / "case_001.txt"

    assert label_path.is_file()
    assert label_path.read_text() == ""
    assert result.annotation_counts["train"] == 0


def test_dataset_yaml_contains_class_names(
    tmp_path,
    exporter,
    class_names,
):
    case = make_case(tmp_path)

    output = tmp_path / "exported"

    exporter.export(
        make_split([case]),
        output,
        class_names,
    )

    config = json.loads(
        (output / "dataset.yaml").read_text()
    )

    assert config["nc"] == 2
    assert config["names"] == ["component", "defect"]
    assert config["train"] == "images/train"
    assert config["val"] == "images/val"
    assert config["test"] == "images/test"


def test_manifest_preserves_case_traceability(
    tmp_path,
    exporter,
    class_names,
):
    case = make_case(tmp_path)

    output = tmp_path / "exported"

    exporter.export(
        make_split([case]),
        output,
        class_names,
    )

    manifest = json.loads(
        (output / "manifest.json").read_text()
    )

    record = manifest["records"][0]

    assert record["case_id"] == case.case_id
    assert record["image_id"] == case.image_id
    assert record["image_sha256"] == case.image_sha256
    assert record["failure_types"] == case.failure_types
    assert record["split"] == "train"
    assert record["object_count"] == 1


@pytest.mark.parametrize(
    "bbox",
    [
        [10, 10, 10, 30],
        [10, 30, 40, 20],
        [-1, 10, 30, 40],
        [10, 10, 101, 40],
        [10, 10, 30],
        [10, 10, float("nan"), 40],
    ],
)
def test_invalid_bounding_boxes_are_rejected(
    tmp_path,
    exporter,
    class_names,
    bbox,
):
    case = make_case(
        tmp_path,
        ground_truth=[
            {
                "class_id": 0,
                "bbox_xyxy": bbox,
            }
        ],
    )

    with pytest.raises(DatasetExportError):
        exporter.export(
            make_split([case]),
            tmp_path / "exported",
            class_names,
        )


def test_missing_class_mapping_is_rejected(
    tmp_path,
    exporter,
):
    case = make_case(
        tmp_path,
        ground_truth=[
            {
                "class_id": 2,
                "bbox_xyxy": [10, 10, 30, 30],
            }
        ],
    )

    with pytest.raises(DatasetExportError):
        exporter.export(
            make_split([case]),
            tmp_path / "exported",
            {0: "component", 1: "defect"},
        )


@pytest.mark.parametrize(
    "mapping",
    [
        {},
        {1: "defect"},
        {0: "component", 2: "defect"},
        {0: "component", 1: "component"},
        {0: ""},
    ],
)
def test_invalid_class_mappings_are_rejected(
    tmp_path,
    exporter,
    mapping,
):
    case = make_case(tmp_path)

    with pytest.raises(DatasetExportError):
        exporter.export(
            make_split([case]),
            tmp_path / "exported",
            mapping,
        )


def test_existing_destination_is_not_overwritten(
    tmp_path,
    exporter,
    class_names,
):
    case = make_case(tmp_path)

    output = tmp_path / "exported"
    output.mkdir()

    marker = output / "keep.txt"
    marker.write_text("existing data")

    with pytest.raises(FileExistsError):
        exporter.export(
            make_split([case]),
            output,
            class_names,
        )

    assert marker.read_text() == "existing data"


def test_duplicate_case_ids_are_rejected(
    tmp_path,
    exporter,
    class_names,
):
    first = make_case(tmp_path, case_id="same")
    second = make_case(tmp_path, case_id="same")

    with pytest.raises(DatasetExportError):
        exporter.export(
            make_split([first], validation=[second]),
            tmp_path / "exported",
            class_names,
        )


def test_missing_image_is_rejected(
    tmp_path,
    exporter,
    class_names,
):
    case = make_case(tmp_path)
    Path(case.image_path).unlink()

    with pytest.raises(DatasetExportError):
        exporter.export(
            make_split([case]),
            tmp_path / "exported",
            class_names,
        )
