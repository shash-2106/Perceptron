
import hashlib
import json

from PIL import Image

from src.storage.models import HardCaseRecord
from src.dataset.splitter import DatasetSplit, SplitConfig
from src.dataset.exporter import YOLODatasetExporter
from src.dataset.validator import YOLODatasetValidator


def create_case(tmp_path, case_id, ground_truth):
    image_path = tmp_path / f"{case_id}.jpg"
    Image.new("RGB", (100, 80), "white").save(image_path)

    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()

    annotation = {
        "image_id": case_id,
        "ground_truth": ground_truth,
        "predictions": [],
        "failure_types": ["missed_detection"],
    }

    return HardCaseRecord(
        case_id=case_id,
        image_id=case_id,
        domain="PCB",
        status="verified_failure",
        failure_types=["missed_detection"],
        image_path=str(image_path),
        annotation_path="",
        image_sha256=digest,
        created_at="2026-11-09T00:00:00Z",
        model_version="test-model",
        tags=["integration-test"],
        metadata={},
        annotation=annotation,
    )


def test_exported_dataset_passes_independent_validation(tmp_path):
    case_with_objects = create_case(
        tmp_path,
        "case_001",
        [
            {
                "class_id": 0,
                "bbox_xyxy": [10, 20, 50, 60],
            },
            {
                "class_id": 1,
                "bbox_xyxy": [60, 10, 90, 40],
            },
        ],
    )

    case_without_objects = create_case(
        tmp_path,
        "case_002",
        [],
    )

    dataset_split = DatasetSplit(
        train=[case_with_objects, case_without_objects],
        validation=[],
        test=[],
        config=SplitConfig(),
    )

    exporter = YOLODatasetExporter()
    validator = YOLODatasetValidator()

    output_dir = tmp_path / "exported_dataset"

    export_result = exporter.export(
        dataset_split=dataset_split,
        output_dir=output_dir,
        class_names={
            0: "component",
            1: "defect",
        },
    )
    '''manifest = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )

    print(json.dumps(manifest["records"][0], indent=2))'''

    report = validator.validate(export_result.output_dir)

    '''print(json.dumps(report.to_dict(), indent=2))'''

    assert report.is_valid, report.to_dict()

    assert report.checked_images == 2
    assert report.checked_labels == 2
    assert report.checked_annotations == 2

    assert report.sample_counts == {
        "train": 2,
        "validation": 0,
        "test": 0,
    }

    assert report.annotation_counts == {
        "train": 2,
        "validation": 0,
        "test": 0,
    }
