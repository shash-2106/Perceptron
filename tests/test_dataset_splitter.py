
from pathlib import Path

import pytest
from PIL import Image

from src.storage import HardCaseStore
from src.dataset.models import DatasetQuery, DatasetSelection
from src.dataset.splitter import (
    DatasetSplitError,
    DatasetSplitter,
    SplitConfig,
)


# ---------------------------------------------------------------------
# Test utilities
# ---------------------------------------------------------------------

def make_image(path: Path, color=(255, 0, 0)):
    image = Image.new("RGB", (64, 64), color)
    image.save(path)
    return path


def valid_payload(image_id="test_image"):
    predictions = []

    ground_truth = [
        {
            "class_id": 0,
            "bbox_xyxy": [10, 10, 30, 30],
        }
    ]

    result = {
        "image_id": image_id,
        "status": "verified_failure",
        "failure_types": ["missed_detection"],
        "failure_counts": {
            "missed_detection": 1,
        },
        "matches": [],
        "failures": [
            {
                "error_type": "missed_detection",
                "prediction_indices": [],
                "ground_truth_indices": [0],
                "iou": 0.0,
                "details": (
                    "Ground-truth object has no matching prediction."
                ),
            }
        ],
        "matching_config": {},
        "requires_human_review": False,
        "vlm_adjudication": {
            "status": "verified_failure",
            "provider": "groq",
            "model": "test-model",
            "annotation_issue": False,
            "requires_human_review": False,
            "decisions": [
                {
                    "failure_index": 0,
                    "decision": "confirmed",
                    "reason": (
                        "The ground-truth region contains a visible "
                        "component, but the detector returned no "
                        "prediction for that region."
                    ),
                }
            ],
        },
    }

    return result, predictions, ground_truth


def save_case(
    store,
    tmp_path,
    image_id,
    color,
    domain="PCB",
    image_path=None,
):
    if image_path is None:
        image_path = make_image(
            tmp_path / f"{image_id}.jpg",
            color=color,
        )

    result, predictions, ground_truth = valid_payload(image_id)

    return store.save_case(
        result=result,
        image_path=image_path,
        predictions=predictions,
        ground_truth=ground_truth,
        domain=domain,
        model_version="test-model-v1",
        tags=["test"],
    )


def make_selection(records):
    return DatasetSelection(
        query=DatasetQuery(),
        cases=records,
        total_scanned=len(records),
    )


@pytest.fixture
def populated_store(tmp_path):
    store = HardCaseStore(tmp_path / "store")

    for i in range(40):
        color = (
            (i * 37) % 256,
            (i * 73) % 256,
            (i * 113) % 256,
        )

        save_case(
            store=store,
            tmp_path=tmp_path,
            image_id=f"image_{i}",
            color=color,
        )

    return store


@pytest.fixture
def populated_selection(populated_store):
    records = populated_store.list_cases(limit=100)

    return make_selection(records)


# ---------------------------------------------------------------------
# Basic split behaviour
# ---------------------------------------------------------------------

def test_split_returns_all_cases(populated_selection):
    splitter = DatasetSplitter()

    result = splitter.split(populated_selection)

    assert result.total_samples == 40

    assert len(result.train) > 0
    assert len(result.validation) > 0
    assert len(result.test) > 0

    assigned_ids = (
        [case.case_id for case in result.train]
        + [case.case_id for case in result.validation]
        + [case.case_id for case in result.test]
    )

    original_ids = {
        case.case_id
        for case in populated_selection.cases
    }

    assert len(assigned_ids) == len(set(assigned_ids))
    assert set(assigned_ids) == original_ids


def test_default_split_ratios_are_approximately_respected(
    populated_selection,
):
    splitter = DatasetSplitter()

    result = splitter.split(populated_selection)

    total = result.total_samples

    train_ratio = len(result.train) / total
    validation_ratio = len(result.validation) / total
    test_ratio = len(result.test) / total

    assert abs(train_ratio - 0.8) <= 0.15
    assert abs(validation_ratio - 0.1) <= 0.10
    assert abs(test_ratio - 0.1) <= 0.10


def test_custom_split_ratios_are_respected(populated_selection):
    config = SplitConfig(
        train_ratio=0.6,
        validation_ratio=0.2,
        test_ratio=0.2,
        random_seed=42,
    )

    result = DatasetSplitter(config).split(populated_selection)

    total = result.total_samples

    assert abs(len(result.train) / total - 0.6) <= 0.15
    assert abs(len(result.validation) / total - 0.2) <= 0.10
    assert abs(len(result.test) / total - 0.2) <= 0.10


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def test_same_seed_produces_same_assignment(populated_selection):
    config = SplitConfig(random_seed=123)

    first = DatasetSplitter(config).split(populated_selection)
    second = DatasetSplitter(config).split(populated_selection)

    assert first.to_dict()["case_ids"] == second.to_dict()["case_ids"]


def test_different_seed_can_produce_different_assignment(
    populated_selection,
):
    first = DatasetSplitter(
        SplitConfig(random_seed=42)
    ).split(populated_selection)

    second = DatasetSplitter(
        SplitConfig(random_seed=99)
    ).split(populated_selection)

    assert first.to_dict()["case_ids"] != second.to_dict()["case_ids"]


# ---------------------------------------------------------------------
# Duplicate image protection
# ---------------------------------------------------------------------

def test_duplicate_images_stay_in_same_partition(tmp_path):
    store = HardCaseStore(tmp_path / "store")

    shared_image = make_image(
        tmp_path / "shared.jpg",
        color=(100, 150, 200),
    )

    first = save_case(
        store=store,
        tmp_path=tmp_path,
        image_id="shared_1",
        color=(100, 150, 200),
        domain="PCB",
        image_path=shared_image,
    )

    second = save_case(
        store=store,
        tmp_path=tmp_path,
        image_id="shared_2",
        color=(100, 150, 200),
        domain="IDD-AW",
        image_path=shared_image,
    )

    # Add enough independent images to make all partitions useful.
    for i in range(18):
        save_case(
            store=store,
            tmp_path=tmp_path,
            image_id=f"unique_{i}",
            color=(
                (i * 31) % 256,
                (i * 59) % 256,
                (i * 97) % 256,
            ),
        )

    selection = make_selection(
        store.list_cases(limit=100)
    )

    result = DatasetSplitter().split(selection)

    partitions = {
        "train": result.train,
        "validation": result.validation,
        "test": result.test,
    }

    first_partition = None
    second_partition = None

    for name, cases in partitions.items():
        ids = {case.case_id for case in cases}

        if first.case_id in ids:
            first_partition = name

        if second.case_id in ids:
            second_partition = name

    assert first_partition is not None
    assert first_partition == second_partition

    assert result.diagnostics["total_duplicate_groups"] == 1
    assert result.diagnostics["duplicate_records"] == 1
    assert result.diagnostics["leakage_check"] == "passed"


def test_unique_images_are_not_marked_as_duplicates(
    populated_selection,
):
    result = DatasetSplitter().split(populated_selection)

    assert result.diagnostics["total_duplicate_groups"] == 0
    assert result.diagnostics["duplicate_records"] == 0


# ---------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------

def test_diagnostics_contain_failure_type_distribution(
    populated_selection,
):
    result = DatasetSplitter().split(populated_selection)

    distribution = result.diagnostics[
        "failure_type_distribution"
    ]

    for split_name in ("train", "validation", "test"):
        assert "missed_detection" in distribution[split_name]


def test_diagnostics_contain_actual_ratios(populated_selection):
    result = DatasetSplitter().split(populated_selection)

    ratios = result.diagnostics["actual_ratios"]

    assert set(ratios) == {
        "train",
        "validation",
        "test",
    }

    assert sum(ratios.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------------
# Invalid inputs and edge cases
# ---------------------------------------------------------------------

def test_empty_selection_is_rejected():
    selection = make_selection([])

    with pytest.raises(DatasetSplitError):
        DatasetSplitter().split(selection)


def test_invalid_selection_type_is_rejected():
    with pytest.raises(ValueError):
        DatasetSplitter().split([])


@pytest.mark.parametrize(
    "ratios",
    [
        (0.7, 0.2, 0.2),
        (0.8, 0.3, -0.1),
        (0.0, 0.5, 0.5),
        (0.8, 0.1, 0.0),
    ],
)
def test_invalid_split_ratios_are_rejected(ratios):
    with pytest.raises(ValueError):
        SplitConfig(
            train_ratio=ratios[0],
            validation_ratio=ratios[1],
            test_ratio=ratios[2],
        )


def test_zero_ratio_partition_remains_empty(populated_selection):
    config = SplitConfig(
        train_ratio=0.8,
        validation_ratio=0.2,
        test_ratio=0.0,
    )

    result = DatasetSplitter(config).split(populated_selection)

    assert len(result.train) > 0
    assert len(result.validation) > 0
    assert result.test == []


def test_missing_image_hash_is_rejected(populated_selection):
    populated_selection.cases[0].image_sha256 = ""

    with pytest.raises(DatasetSplitError):
        DatasetSplitter().split(populated_selection)
