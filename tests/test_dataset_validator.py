
import hashlib
import json

import pytest
from PIL import Image

from src.dataset.validator import YOLODatasetValidator


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_dataset(root, label_text="0 0.3 0.5 0.4 0.5\n"):
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)

    image_path = root / "images" / "train" / "case_001.jpg"
    label_path = root / "labels" / "train" / "case_001.txt"

    Image.new("RGB", (100, 80), "white").save(image_path)
    label_path.write_text(label_text, encoding="utf-8")

    image_hash = sha256(image_path)

    object_count = sum(
        1 for line in label_text.splitlines() if line.strip()
    )

    config = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,
        "names": ["component", "defect"],
    }

    manifest = {
        "schema_version": 1,
        "format": "YOLO",
        "coordinate_format": "normalized_xywh",
        "source_coordinate_format": "absolute_xyxy",
        "labels_source": "ground_truth_only",
        "class_names": {
            "0": "component",
            "1": "defect",
        },
        "sample_counts": {
            "train": 1,
            "validation": 0,
            "test": 0,
        },
        "annotation_counts": {
            "train": object_count,
            "validation": 0,
            "test": 0,
        },
        "records": [
            {
                "case_id": "case_001",
                "image_id": "image_001",
                "domain": "PCB",
                "split": "train",
                "image": "images/train/case_001.jpg",
                "label": "labels/train/case_001.txt",
                "image_sha256": image_hash,
                "image_width": 100,
                "image_height": 80,
                "object_count": object_count,
                "failure_types": ["missed_detection"],
                "model_version": "test-model",
                "tags": [],
                "created_at": "2026-11-09T00:00:00Z",
            }
        ],
    }

    (root / "dataset.yaml").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return image_path, label_path


@pytest.fixture
def validator():
    return YOLODatasetValidator()


def test_valid_dataset_passes(tmp_path, validator):
    create_dataset(tmp_path)

    report = validator.validate(tmp_path)

    assert report.is_valid
    assert report.errors == []
    assert report.checked_images == 1
    assert report.checked_labels == 1
    assert report.checked_annotations == 1
    assert report.sample_counts == {
        "train": 1,
        "validation": 0,
        "test": 0,
    }


def test_empty_label_file_is_valid(tmp_path, validator):
    create_dataset(tmp_path, label_text="")

    report = validator.validate(tmp_path)

    print(json.dumps(report.to_dict(), indent=2))

    assert report.is_valid
    assert report.checked_labels == 1
    assert report.checked_annotations == 0


def test_missing_dataset_directory_fails(tmp_path, validator):
    report = validator.validate(tmp_path / "missing")

    assert not report.is_valid
    assert "DATASET_DIRECTORY_MISSING" in {
        issue.code for issue in report.errors
    }


def test_missing_manifest_fails(tmp_path, validator):
    create_dataset(tmp_path)
    (tmp_path / "manifest.json").unlink()

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "MANIFEST_MISSING" in {
        issue.code for issue in report.errors
    }


def test_missing_image_fails(tmp_path, validator):
    image_path, _ = create_dataset(tmp_path)
    image_path.unlink()

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "IMAGE_MISSING" in {
        issue.code for issue in report.errors
    }


def test_missing_label_fails(tmp_path, validator):
    _, label_path = create_dataset(tmp_path)
    label_path.unlink()

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "LABEL_MISSING" in {
        issue.code for issue in report.errors
    }


def test_image_hash_mismatch_fails(tmp_path, validator):
    image_path, _ = create_dataset(tmp_path)
    Image.new("RGB", (100, 80), "black").save(image_path)

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "IMAGE_HASH_MISMATCH" in {
        issue.code for issue in report.errors
    }


@pytest.mark.parametrize(
    "label_text, expected_code",
    [
        ("2 0.3 0.5 0.4 0.5\n", "INVALID_CLASS_ID"),
        ("-1 0.3 0.5 0.4 0.5\n", "INVALID_CLASS_ID"),
        ("0 0.3 0.5 0.4\n", "INVALID_LABEL_FORMAT"),
        ("0 abc 0.5 0.4 0.5\n", "NON_NUMERIC_LABEL"),
        ("0 0.3 0.5 0 0.5\n", "NON_POSITIVE_BOX_SIZE"),
        ("0 0.3 0.5 -0.4 0.5\n", "NON_POSITIVE_BOX_SIZE"),
        ("0 1.2 0.5 0.4 0.5\n", "COORDINATE_OUT_OF_RANGE"),
        ("0 0.1 0.5 0.4 0.5\n", "BOX_OUTSIDE_IMAGE"),
        ("0 nan 0.5 0.4 0.5\n", "NON_FINITE_COORDINATE"),
    ],
)
def test_invalid_labels_are_rejected(
    tmp_path,
    validator,
    label_text,
    expected_code,
):
    create_dataset(tmp_path, label_text=label_text)

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert expected_code in {issue.code for issue in report.errors}


def test_manifest_object_count_mismatch_fails(tmp_path, validator):
    create_dataset(tmp_path)

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["records"][0]["object_count"] = 5
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "OBJECT_COUNT_MISMATCH" in {
        issue.code for issue in report.errors
    }


def test_manifest_sample_count_mismatch_fails(tmp_path, validator):
    create_dataset(tmp_path)

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sample_counts"]["train"] = 10
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "SAMPLE_COUNT_MISMATCH" in {
        issue.code for issue in report.errors
    }


def test_unmanifested_image_fails(tmp_path, validator):
    create_dataset(tmp_path)

    extra_image = tmp_path / "images" / "train" / "extra.jpg"
    Image.new("RGB", (100, 80), "white").save(extra_image)

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "UNMANIFESTED_IMAGE" in {
        issue.code for issue in report.errors
    }


def test_unmanifested_label_fails(tmp_path, validator):
    create_dataset(tmp_path)

    extra_label = tmp_path / "labels" / "train" / "extra.txt"
    extra_label.write_text("", encoding="utf-8")

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "UNMANIFESTED_LABEL" in {
        issue.code for issue in report.errors
    }


def test_manifest_path_traversal_is_rejected(tmp_path, validator):
    create_dataset(tmp_path)

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["records"][0]["image"] = "../../outside.jpg"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "INVALID_RECORD_PATH" in {
        issue.code for issue in report.errors
    }


def test_cross_split_duplicate_hash_is_rejected(tmp_path, validator):
    image_path, _ = create_dataset(tmp_path)

    # Add another record in validation with the same image hash.
    validation_image = tmp_path / "images" / "val" / "case_002.jpg"
    validation_label = tmp_path / "labels" / "val" / "case_002.txt"

    Image.new("RGB", (100, 80), "white").save(validation_image)
    validation_label.write_text(
        "0 0.3 0.5 0.4 0.5\n",
        encoding="utf-8",
    )

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    second_record = dict(manifest["records"][0])
    second_record.update({
        "case_id": "case_002",
        "image_id": "image_002",
        "split": "validation",
        "image_path": "images/val/case_002.jpg",
        "label_path": "labels/val/case_002.txt",
        "image_sha256": sha256(image_path),
    })

    manifest["records"].append(second_record)
    manifest["sample_counts"]["validation"] = 1
    manifest["annotation_counts"]["validation"] = 1

    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = validator.validate(tmp_path)

    assert not report.is_valid
    assert "CROSS_SPLIT_DUPLICATE" in {
        issue.code for issue in report.errors
    }


def test_report_can_be_serialized(tmp_path, validator):
    create_dataset(tmp_path)

    report = validator.validate(tmp_path)
    serialized = report.to_dict()

    assert serialized["is_valid"] is True
    assert serialized["summary"]["error_count"] == 0
    assert isinstance(serialized["errors"], list)
    assert isinstance(serialized["warnings"], list)
