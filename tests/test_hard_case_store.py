import json
from pathlib import Path

import pytest
from PIL import Image

from src.storage import (
    ArtifactError,
    CaseNotFoundError,
    DuplicateCaseError,
    HardCaseStore,
    ValidationError,
    validate_hard_case,
)


# ---------------------------------------------------------------------
# Test utilities
# ---------------------------------------------------------------------

def make_image(path: Path, color=(255, 0, 0)):
    """Create a synthetic RGB image for testing."""

    image = Image.new(
        "RGB",
        (64, 64),
        color
    )

    image.save(path)

    return path


def valid_payload():
    """
    Create a valid Task 1 result.

    Scenario:
        - One ground-truth object.
        - No model predictions.
        - Deterministic matcher identifies a missed detection.
        - VLM individually confirms the failure.
    """

    predictions = []

    ground_truth = [
        {
            "class_id": 0,
            "bbox_xyxy": [10, 10, 30, 30],
        }
    ]

    result = {
        "image_id": "pcb_001",

        "status": "verified_failure",

        "failure_types": [
            "missed_detection"
        ],

        "failure_counts": {
            "missed_detection": 1
        },

        "matches": [],

        "failures": [
            {
                "error_type": "missed_detection",

                "prediction_indices": [],

                "ground_truth_indices": [0],

                "iou": 0.0,

                "details": (
                    "Ground-truth object has no "
                    "matching prediction."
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
                        "The ground-truth region contains "
                        "a visible component, but the detector "
                        "returned no prediction for that region."
                    ),
                }
            ],
        },
    }

    return result, predictions, ground_truth


# ---------------------------------------------------------------------
# Successful persistence
# ---------------------------------------------------------------------

def test_save_retrieve_and_integrity(tmp_path):
    """A valid confirmed failure should be persisted correctly."""

    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    record = store.save_case(
        result=result,
        image_path=image,
        predictions=predictions,
        ground_truth=ground_truth,
        domain="PCB",
        model_version="pcb-yolo-v1",
        tags=["small-object"],
    )

    assert record.status == "verified_failure"

    assert record.failure_types == [
        "missed_detection"
    ]

    assert (
        record.annotation["confirmed_failures"][0]["vlm_decision"]
        == "confirmed"
    )

    assert Path(record.image_path).is_file()

    assert Path(record.annotation_path).is_file()

    retrieved = store.get_case(
        record.case_id
    )

    assert retrieved.annotation["ground_truth"] == ground_truth

    report = store.verify_integrity()

    assert report.ok is True

    assert report.checked_cases == 1


# ---------------------------------------------------------------------
# Rejection of unverified cases
# ---------------------------------------------------------------------

def test_rejected_result_not_saved(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    result["status"] = "rejected"

    store = HardCaseStore(
        tmp_path / "store"
    )

    with pytest.raises(ValidationError):

        store.save_case(
            result,
            image,
            predictions,
            ground_truth,
            "PCB",
        )


def test_uncertain_result_not_saved(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    result["status"] = "uncertain"

    result["vlm_adjudication"]["status"] = "uncertain"

    result["vlm_adjudication"]["decisions"][0]["decision"] = (
        "uncertain"
    )

    store = HardCaseStore(
        tmp_path / "store"
    )

    with pytest.raises(ValidationError):

        store.save_case(
            result,
            image,
            predictions,
            ground_truth,
            "PCB",
        )


# ---------------------------------------------------------------------
# Individual decision filtering
# ---------------------------------------------------------------------

def test_mixed_decisions_only_confirmed_failures_are_stored(tmp_path):
    """
    A rejected candidate must not enter the stored annotation,
    even when another candidate is confirmed.
    """

    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    # Add a second ground-truth object.
    ground_truth.append(
        {
            "class_id": 1,
            "bbox_xyxy": [35, 35, 55, 55],
        }
    )

    # Add a second deterministic candidate.
    result["failures"].append(
        {
            "error_type": "missed_detection",

            "prediction_indices": [],

            "ground_truth_indices": [1],

            "iou": 0.0,

            "details": (
                "Second object has no matching prediction."
            ),
        }
    )

    # Explicitly reject the second candidate.
    result["vlm_adjudication"]["decisions"].append(
        {
            "failure_index": 1,

            "decision": "rejected",

            "reason": (
                "The region does not contain the claimed object."
            ),
        }
    )

    store = HardCaseStore(
        tmp_path / "store"
    )

    record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    confirmed = record.annotation["confirmed_failures"]

    assert len(confirmed) == 1

    assert confirmed[0]["failure_index"] == 0


# ---------------------------------------------------------------------
# Confirmation guardrails
# ---------------------------------------------------------------------

def test_generic_reasoning_is_rejected(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    result["vlm_adjudication"]["decisions"][0]["reason"] = (
        "This is a failure."
    )

    store = HardCaseStore(
        tmp_path / "store"
    )

    with pytest.raises(ValidationError):

        store.save_case(
            result,
            image,
            predictions,
            ground_truth,
            "PCB",
        )


def test_missing_decision_is_not_confirmed():
    result, predictions, ground_truth = valid_payload()

    result["vlm_adjudication"]["decisions"] = []

    validation = validate_hard_case(
        result,
        predictions,
        ground_truth,
    )

    assert validation.eligible_for_storage is False

    assert validation.confirmed_failures == []


def test_duplicate_failure_indices_are_rejected():
    result, predictions, ground_truth = valid_payload()

    result["vlm_adjudication"]["decisions"].append(
        {
            "failure_index": 0,
            "decision": "confirmed",
            "reason": (
                "The object is visible in the image but "
                "the detector failed to identify it."
            ),
        }
    )

    validation = validate_hard_case(
        result,
        predictions,
        ground_truth,
    )

    assert validation.eligible_for_storage is False


def test_invalid_failure_index_is_rejected():
    result, predictions, ground_truth = valid_payload()

    result["vlm_adjudication"]["decisions"][0]["failure_index"] = 10

    validation = validate_hard_case(
        result,
        predictions,
        ground_truth,
    )

    assert validation.eligible_for_storage is False


def test_annotation_issue_blocks_storage():
    result, predictions, ground_truth = valid_payload()

    result["vlm_adjudication"]["annotation_issue"] = True

    validation = validate_hard_case(
        result,
        predictions,
        ground_truth,
    )

    assert validation.eligible_for_storage is False


def test_human_review_flag_blocks_storage():
    result, predictions, ground_truth = valid_payload()

    result["requires_human_review"] = True

    validation = validate_hard_case(
        result,
        predictions,
        ground_truth,
    )

    assert validation.eligible_for_storage is False


# ---------------------------------------------------------------------
# Evidence validation
# ---------------------------------------------------------------------

def test_invalid_ground_truth_reference_is_rejected(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    result["failures"][0]["ground_truth_indices"] = [99]

    store = HardCaseStore(
        tmp_path / "store"
    )

    with pytest.raises(ValidationError):

        store.save_case(
            result,
            image,
            predictions,
            ground_truth,
            "PCB",
        )


def test_invalid_prediction_reference_is_rejected(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    # Change failure to a false positive with an invalid prediction index.
    result["failures"][0] = {
        "error_type": "false_positive",
        "prediction_indices": [99],
        "ground_truth_indices": [],
        "iou": 0.0,
        "details": "Unmatched prediction."
    }

    store = HardCaseStore(
        tmp_path / "store"
    )

    with pytest.raises(ValidationError):

        store.save_case(
            result,
            image,
            predictions,
            ground_truth,
            "PCB",
        )


# ---------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------

def test_duplicate_within_same_domain_is_rejected(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    with pytest.raises(DuplicateCaseError):

        store.save_case(
            result,
            image,
            predictions,
            ground_truth,
            "PCB",
        )


def test_same_image_can_be_stored_in_different_domains(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    pcb_record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    idd_record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "IDD-AW",
    )

    assert pcb_record.domain == "PCB"

    assert idd_record.domain == "IDD-AW"


# ---------------------------------------------------------------------
# Query and filtering
# ---------------------------------------------------------------------

def test_filter_by_domain(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    cases = store.list_cases(
        domain="PCB"
    )

    assert len(cases) == 1


def test_filter_by_failure_type(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    cases = store.list_cases(
        failure_type="missed_detection"
    )

    assert len(cases) == 1


def test_filter_by_class_id(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    cases = store.list_cases(
        class_id=0
    )

    assert len(cases) == 1


def test_filter_by_tag(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
        tags=["low-light"],
    )

    cases = store.list_cases(
        tag="low-light"
    )

    assert len(cases) == 1


def test_pagination_validation(tmp_path):
    store = HardCaseStore(
        tmp_path / "store"
    )

    with pytest.raises(ValidationError):

        store.list_cases(
            limit=0
        )

    with pytest.raises(ValidationError):

        store.list_cases(
            offset=-1
        )


# ---------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------

def test_records_survive_store_reinitialization(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store_path = tmp_path / "store"

    store = HardCaseStore(
        store_path
    )

    record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    # Simulate reopening the storage layer in a new process.
    reopened_store = HardCaseStore(
        store_path
    )

    retrieved = reopened_store.get_case(
        record.case_id
    )

    assert retrieved.case_id == record.case_id

    assert retrieved.domain == "PCB"

    assert retrieved.annotation is not None


# ---------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------

def test_delete_case_removes_database_record_and_artifacts(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    image_path = Path(record.image_path)

    annotation_path = Path(record.annotation_path)

    assert image_path.exists()

    assert annotation_path.exists()

    deleted = store.delete_case(
        record.case_id
    )

    assert deleted is True

    assert not image_path.exists()

    assert not annotation_path.exists()

    assert store.list_cases(
        domain="PCB"
    ) == []

    with pytest.raises(CaseNotFoundError):

        store.get_case(
            record.case_id
        )

    assert store.verify_integrity().ok is True


def test_delete_nonexistent_case_returns_false(tmp_path):
    store = HardCaseStore(
        tmp_path / "store"
    )

    assert store.delete_case(
        "nonexistent-case-id"
    ) is False


# ---------------------------------------------------------------------
# Integrity verification
# ---------------------------------------------------------------------

def test_image_hash_mismatch_is_detected(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    Path(record.image_path).write_bytes(
        b"tampered image content"
    )

    report = store.verify_integrity()

    assert report.ok is False

    assert any(
        issue.kind == "image_hash_mismatch"
        for issue in report.issues
    )


def test_missing_image_is_detected(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    Path(record.image_path).unlink()

    report = store.verify_integrity()

    assert any(
        issue.kind == "missing_image"
        for issue in report.issues
    )


def test_missing_annotation_is_detected(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    Path(record.annotation_path).unlink()

    report = store.verify_integrity()

    assert any(
        issue.kind == "missing_annotation"
        for issue in report.issues
    )


def test_orphan_image_is_detected(tmp_path):
    store = HardCaseStore(
        tmp_path / "store"
    )

    orphan_path = (
        store.images_dir / "orphan.jpg"
    )

    make_image(orphan_path)

    report = store.verify_integrity()

    assert any(
        issue.kind == "orphan_image"
        for issue in report.issues
    )


def test_invalid_annotation_json_is_detected(tmp_path):
    image = make_image(
        tmp_path / "input.jpg"
    )

    result, predictions, ground_truth = valid_payload()

    store = HardCaseStore(
        tmp_path / "store"
    )

    record = store.save_case(
        result,
        image,
        predictions,
        ground_truth,
        "PCB",
    )

    Path(record.annotation_path).write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    report = store.verify_integrity()

    assert any(
        issue.kind == "invalid_annotation"
        for issue in report.issues
    )