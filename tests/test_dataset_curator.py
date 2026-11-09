
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.storage import HardCaseStore
from src.dataset.models import DatasetQuery
from src.dataset.curator import (
    DatasetCurator,
    DatasetCurationError,
)


# ---------------------------------------------------------------------
# Test utilities and helpers
# ---------------------------------------------------------------------

def selected_fixture_ids(selection):
    return {
        case.annotation["image_id"].removeprefix("image_")
        for case in selection.cases
    }

def create_hard_case(
    store,
    tmp_path,
    case_id,
    failure_type="missed_detection",
    ground_truth_classes=None,
    prediction_classes=None,
    tags=None,
    model_version="pcb-yolo-v1",
    domain="PCB",
):
    """
    Create and persist a valid hard case using the actual HardCaseStore.

    Each case receives a unique image to avoid SHA-256 duplicate
    detection.
    """

    ground_truth_classes = ground_truth_classes or []
    prediction_classes = prediction_classes or []
    tags = tags or []

    ground_truth = [
        {
            "class_id": class_id,
            "bbox_xyxy": [
                10 + index,
                10 + index,
                30 + index,
                30 + index,
            ],
        }
        for index, class_id in enumerate(ground_truth_classes)
    ]

    predictions = [
        {
            "class_id": class_id,
            "bbox_xyxy": [
                10 + index,
                10 + index,
                30 + index,
                30 + index,
        ]}
        for index, class_id in enumerate(prediction_classes)
    ]

    if failure_type == "missed_detection":
        prediction_indices = []
        ground_truth_indices = list(range(len(ground_truth)))

    elif failure_type == "false_positive":
        prediction_indices = list(range(len(predictions)))
        ground_truth_indices = []

    elif failure_type in {"wrong_class", "localization_error"}:
        prediction_indices = list(range(len(predictions)))
        ground_truth_indices = list(range(len(ground_truth)))

    else:
        raise ValueError(
            f"Unsupported test failure type: {failure_type}"
        )

    failure = {
        "error_type": failure_type,
        "prediction_indices": prediction_indices,
        "ground_truth_indices": ground_truth_indices,
        "iou": 0.0,
        "details": f"Test failure: {failure_type}.",
    }

    result = {
        "image_id": f"image_{case_id}",
        "status": "verified_failure",
        "failure_types": [failure_type],
        "failure_counts": {
            failure_type: 1,
        },
        "matches": [],
        "failures": [failure],
        "matching_config": {},
        "requires_human_review": False,
        "vlm_adjudication": {
            "status": "verified_failure",
            "provider": "test",
            "model": "test-model",
            "annotation_issue": False,
            "requires_human_review": False,
            "decisions": [
                {
                    "failure_index": 0,
                    "decision": "confirmed",
                    "reason": (
                        "The visual evidence supports the "
                        "deterministic failure identified by "
                        "the matching process."
                    ),
                }
            ],
        },
    }

    # Unique image content for every case.
    image_path = tmp_path / f"{case_id}.jpg"

    color_seed = sum(ord(char) for char in case_id)

    image = Image.new(
        "RGB",
        (64, 64),
        (
            color_seed % 256,
            (color_seed * 2) % 256,
            (color_seed * 3) % 256,
        ),
    )

    image.save(image_path)

    return store.save_case(
        result=result,
        image_path=image_path,
        predictions=predictions,
        ground_truth=ground_truth,
        domain=domain,
        model_version=model_version,
        tags=tags,
    )


@pytest.fixture
def populated_store(tmp_path):
    """
    Create a real HardCaseStore containing four representative cases.
    """

    store = HardCaseStore(
        tmp_path / "hard_cases"
    )

    create_hard_case(
        store,
        tmp_path,
        case_id="A",
        failure_type="missed_detection",
        ground_truth_classes=[0, 2],
        prediction_classes=[5],
        tags=["low-light", "small-object"],
        model_version="pcb-yolo-v1",
    )

    create_hard_case(
        store,
        tmp_path,
        case_id="B",
        failure_type="false_positive",
        ground_truth_classes=[],
        prediction_classes=[0],
        tags=["low-light"],
        model_version="pcb-yolo-v1",
    )

    create_hard_case(
        store,
        tmp_path,
        case_id="C",
        failure_type="wrong_class",
        ground_truth_classes=[2],
        prediction_classes=[0],
        tags=["small-object"],
        model_version="pcb-yolo-v2",
    )

    create_hard_case(
        store,
        tmp_path,
        case_id="D",
        failure_type="missed_detection",
        ground_truth_classes=[0],
        prediction_classes=[],
        tags=["low-light", "small-object"],
        model_version="pcb-yolo-v1",
    )

    return store


@pytest.fixture
def curator(populated_store):
    return DatasetCurator(
        store=populated_store,
        page_size=2,
    )


# ---------------------------------------------------------------------
# Basic retrieval
# ---------------------------------------------------------------------

def test_curator_returns_all_cases_without_filters(curator):
    selection = curator.curate(
        DatasetQuery()
    )

    assert selection.sample_count == 4

    assert selected_fixture_ids(selection) == {
        "A", "B", "C", "D"
    }

    assert selection.total_scanned == 4


def test_empty_selection_is_valid(curator):
    selection = curator.curate(
        DatasetQuery(
            domain="NON_EXISTENT_DOMAIN",
        )
    )

    assert selection.sample_count == 0
    assert selection.cases == []
    assert selection.total_scanned == 0


def test_selection_summary(curator):
    selection = curator.curate(
        DatasetQuery(
            failure_types=("missed_detection",),
        )
    )

    summary = selection.to_dict()

    assert summary["sample_count"] == 2
    assert summary["total_scanned"] == 4
    assert len(summary["case_ids"]) == 2


# ---------------------------------------------------------------------
# Failure-type filtering
# ---------------------------------------------------------------------

def test_filter_by_single_failure_type(curator):
    selection = curator.curate(
        DatasetQuery(
            failure_types=("missed_detection",),
        )
    )

    assert selected_fixture_ids(selection) == {
        "A", "D"
    }


def test_filter_by_multiple_failure_types(curator):
    selection = curator.curate(
        DatasetQuery(
            failure_types=(
                "missed_detection",
                "wrong_class",
            ),
        )
    )

    assert selected_fixture_ids(selection) == {
        "A", "C", "D"
    }


def test_failure_type_filter_returns_empty_when_no_match(curator):
    selection = curator.curate(
        DatasetQuery(
            failure_types=("localization_error",),
        )
    )

    assert selection.sample_count == 0


# ---------------------------------------------------------------------
# Ground-truth class filtering
# ---------------------------------------------------------------------

def test_filter_by_ground_truth_class(curator):
    selection = curator.curate(
        DatasetQuery(
            ground_truth_class_ids=("0",),
        )
    )

    assert selected_fixture_ids(selection) == {
        "A", "D"
    }


def test_multiple_ground_truth_classes_use_or_semantics(curator):
    selection = curator.curate(
        DatasetQuery(
            ground_truth_class_ids=("0", "2"),
        )
    )

    assert selected_fixture_ids(selection) == {
        "A", "C", "D"
    }


def test_prediction_class_does_not_qualify_case(curator):
    """
    Case B has a prediction of class 0 but no ground-truth objects.

    It must not qualify for a ground-truth class 0 query.
    """

    selection = curator.curate(
        DatasetQuery(
            ground_truth_class_ids=("0",),
        )
    )

    assert "B" not in selection.case_ids


def test_prediction_only_class_does_not_qualify_case(
    tmp_path,
    populated_store,
):
    selection = DatasetCurator(
        store=populated_store,
    ).curate(
        DatasetQuery(
            ground_truth_class_ids=("5",),
        )
    )

    # Class 5 exists only in case A's predictions.
    assert selection.sample_count == 0


# ---------------------------------------------------------------------
# Tag filtering
# ---------------------------------------------------------------------

def test_tag_match_all_requires_every_tag(curator):
    selection = curator.curate(
        DatasetQuery(
            tags=("low-light", "small-object"),
            tag_match="all",
        )
    )

    assert selected_fixture_ids(selection) == {
        "A", "D"
    }


def test_tag_match_any_requires_at_least_one_tag(curator):
    selection = curator.curate(
        DatasetQuery(
            tags=("low-light", "small-object"),
            tag_match="any",
        )
    )

    assert selected_fixture_ids(selection) == {
        "A", "B", "C", "D"
    }


def test_tag_filter_with_no_match(curator):
    selection = curator.curate(
        DatasetQuery(
            tags=("thermal-anomaly",),
        )
    )

    assert selection.sample_count == 0


def test_tag_filter_is_case_sensitive(curator):
    selection = curator.curate(
        DatasetQuery(
            tags=("LOW-LIGHT",),
        )
    )

    assert selection.sample_count == 0


# ---------------------------------------------------------------------
# Model-version filtering
# ---------------------------------------------------------------------

def test_filter_by_model_version(curator):
    selection = curator.curate(
        DatasetQuery(
            model_version="pcb-yolo-v1",
        )
    )

    assert selected_fixture_ids(selection) == {
        "A", "B", "D"
    }


def test_model_version_filter_is_exact(curator):
    selection = curator.curate(
        DatasetQuery(
            model_version="pcb-yolo",
        )
    )

    assert selection.sample_count == 0


# ---------------------------------------------------------------------
# Combined filters
# ---------------------------------------------------------------------

def test_combined_filters_use_and_semantics(curator):
    selection = curator.curate(
        DatasetQuery(
            domain="PCB",
            failure_types=("missed_detection",),
            ground_truth_class_ids=("0",),
            tags=("low-light", "small-object"),
            tag_match="all",
            model_version="pcb-yolo-v1",
        )
    )

    assert selected_fixture_ids(selection) == {
        "A", "D"
    }


def test_combined_filters_exclude_partial_matches(curator):
    selection = curator.curate(
        DatasetQuery(
            failure_types=("missed_detection",),
            ground_truth_class_ids=("0",),
            model_version="pcb-yolo-v2",
        )
    )

    assert selection.sample_count == 0


# ---------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------

def test_curator_retrieves_multiple_pages(
    tmp_path,
    populated_store,
):
    curator = DatasetCurator(
        store=populated_store,
        page_size=2,
    )

    selection = curator.curate(
        DatasetQuery()
    )

    assert selection.sample_count == 4
    assert selection.total_scanned == 4

    # All records must be retrieved despite the page size of two.
    assert selected_fixture_ids(selection) == {
        "A", "B", "C", "D"
    }


def test_curator_handles_partial_final_page(
    tmp_path,
):
    store = HardCaseStore(
        tmp_path / "hard_cases"
    )

    for index in range(5):
        create_hard_case(
            store,
            tmp_path,
            case_id=f"CASE_{index}",
            ground_truth_classes=[0],
        )

    curator = DatasetCurator(
        store=store,
        page_size=2,
    )

    selection = curator.curate(
        DatasetQuery()
    )

    assert selection.sample_count == 5
    assert selection.total_scanned == 5


# ---------------------------------------------------------------------
# Annotation validation
# ---------------------------------------------------------------------

def test_missing_annotation_is_rejected(
    tmp_path,
    populated_store,
):
    record = populated_store.list_cases(
        domain="PCB",
        limit=10,
    )[0]

    Path(record.annotation_path).unlink()

    curator = DatasetCurator(
        store=populated_store,
    )

    with pytest.raises(DatasetCurationError):
        curator.curate(
            DatasetQuery(
                ground_truth_class_ids=("0",),
            )
        )


def test_missing_ground_truth_field_is_rejected(
    tmp_path,
    populated_store,
):
    record = populated_store.list_cases(
        domain="PCB",
        limit=10,
    )[0]

    annotation_path = Path(record.annotation_path)

    payload = json.loads(
        annotation_path.read_text(encoding="utf-8")
    )

    del payload["ground_truth"]

    annotation_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(DatasetCurationError):
        DatasetCurator(
            store=populated_store,
        ).curate(
            DatasetQuery(
                ground_truth_class_ids=("0",),
            )
        )


def test_non_list_ground_truth_is_rejected(
    tmp_path,
    populated_store,
):
    record = populated_store.list_cases(
        domain="PCB",
        limit=10,
    )[0]

    annotation_path = Path(record.annotation_path)

    payload = json.loads(
        annotation_path.read_text(encoding="utf-8")
    )

    payload["ground_truth"] = {
        "class_id": 0,
    }

    annotation_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(DatasetCurationError):
        DatasetCurator(
            store=populated_store,
        ).curate(
            DatasetQuery(
                ground_truth_class_ids=("0",),
            )
        )


def test_non_dictionary_ground_truth_item_is_rejected(
    tmp_path,
    populated_store,
):
    record = populated_store.list_cases(
        domain="PCB",
        limit=10,
    )[0]

    annotation_path = Path(record.annotation_path)

    payload = json.loads(
        annotation_path.read_text(encoding="utf-8")
    )

    payload["ground_truth"] = ["invalid"]

    annotation_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(DatasetCurationError):
        DatasetCurator(
            store=populated_store,
        ).curate(
            DatasetQuery(
                ground_truth_class_ids=("0",),
            )
        )


def test_missing_class_id_is_rejected(
    tmp_path,
    populated_store,
):
    record = populated_store.list_cases(
        domain="PCB",
        limit=10,
    )[0]

    annotation_path = Path(record.annotation_path)

    payload = json.loads(
        annotation_path.read_text(encoding="utf-8")
    )

    payload["ground_truth"] = [
        {
            "bbox_xyxy": [10, 10, 20, 20],
        }
    ]

    annotation_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(DatasetCurationError):
        DatasetCurator(
            store=populated_store,
        ).curate(
            DatasetQuery(
                ground_truth_class_ids=("0",),
            )
        )


# ---------------------------------------------------------------------
# Query and constructor validation
# ---------------------------------------------------------------------

def test_invalid_tag_match_is_rejected():
    with pytest.raises(ValueError):
        DatasetQuery(
            tags=("low-light",),
            tag_match="invalid",
        )


def test_single_string_failure_type_is_rejected():
    with pytest.raises(ValueError):
        DatasetQuery(
            failure_types="missed_detection",
        )


def test_duplicate_tags_are_rejected():
    with pytest.raises(ValueError):
        DatasetQuery(
            tags=("low-light", "low-light"),
        )


def test_empty_tag_is_rejected():
    with pytest.raises(ValueError):
        DatasetQuery(
            tags=("low-light", ""),
        )


def test_invalid_page_size_is_rejected(tmp_path):
    store = HardCaseStore(
        tmp_path / "hard_cases"
    )

    with pytest.raises(ValueError):
        DatasetCurator(
            store=store,
            page_size=0,
        )


def test_wrong_store_type_is_rejected():
    with pytest.raises(ValueError):
        DatasetCurator(
            store=object(),
        )


def test_invalid_query_type_is_rejected(tmp_path):
    store = HardCaseStore(
        tmp_path / "hard_cases"
    )

    curator = DatasetCurator(
        store=store,
    )

    with pytest.raises(ValueError):
        curator.curate(
            {"domain": "PCB"}
        )
