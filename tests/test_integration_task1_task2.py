from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.perception.judge import VLMJudge
from src.storage import (
    HardCaseStore,
    ValidationError,
)


# ---------------------------------------------------------------------
# Mock VLM adjudicator
# ---------------------------------------------------------------------

class MockVLMAdjudicator:
    """
    Deterministic adjudicator for integration testing.

    This replaces the external Groq call while preserving the
    VLMAdjudicator interface expected by VLMJudge.
    """

    def adjudicate(
        self,
        image_path,
        predictions,
        ground_truth,
        deterministic_analysis,
    ):
        failures = deterministic_analysis["failures"]

        decisions = []

        for index, failure in enumerate(failures):

            decisions.append({
                "failure_index": index,

                "decision": "confirmed",

                "reason": (
                    f"The image visually supports the "
                    f"{failure['error_type']} failure. "
                    "The relevant ground-truth or prediction "
                    "evidence is consistent with this failure."
                ),
            })

        return {
            "status": "verified_failure",

            "provider": "mock",

            "model": "integration-test-model",

            "annotation_issue": False,

            "requires_human_review": False,

            "decisions": decisions,
        }


# ---------------------------------------------------------------------
# Synthetic test image
# ---------------------------------------------------------------------

def create_test_image(path: Path) -> Path:
    """
    Create an image containing a visible red rectangle.

    The ground truth will contain this object, while the detector
    predictions will be empty.

    This produces a deterministic missed_detection candidate.
    """

    image = Image.new(
        "RGB",
        (512, 512),
        color="white",
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        [180, 120, 360, 340],
        fill="red",
    )

    image.save(path)

    return path


# ---------------------------------------------------------------------
# Task 1 -> Task 2 integration test
# ---------------------------------------------------------------------

def test_task1_to_task2_end_to_end(tmp_path):
    """
    Verify the complete flow:

        Image
          |
        VLMJudge
          |
        Deterministic matching
          |
        Mock VLM adjudication
          |
        HardCaseStore
          |
        Retrieval
          |
        Restart
          |
        Integrity verification
          |
        Deletion
    """

    # ---------------------------------------------------------------
    # 1. Prepare synthetic image
    # ---------------------------------------------------------------

    image_path = create_test_image(
        tmp_path / "integration_image.png"
    )

    # ---------------------------------------------------------------
    # 2. Prepare predictions and ground truth
    # ---------------------------------------------------------------

    predictions = []

    ground_truth = [
        {
            "class_id": 0,

            "bbox_xyxy": [
                180,
                120,
                360,
                340,
            ],
        }
    ]

    # ---------------------------------------------------------------
    # 3. Instantiate actual Task 1 judge
    # ---------------------------------------------------------------

    adjudicator = MockVLMAdjudicator()

    judge = VLMJudge(
        adjudicator=adjudicator
    )

    judge_result = judge.evaluate(
        image=image_path,
        predictions=predictions,
        ground_truth=ground_truth,
        image_id="integration_test_001",
    )

    # ---------------------------------------------------------------
    # 4. Verify Task 1 output
    # ---------------------------------------------------------------

    assert judge_result["status"] == "verified_failure"

    assert judge_result["failure_types"] == [
        "missed_detection"
    ]

    assert judge_result["failure_counts"] == {
        "missed_detection": 1
    }

    assert judge_result["requires_human_review"] is False

    assert judge_result["vlm_adjudication"]["status"] == (
        "verified_failure"
    )

    assert judge_result["vlm_adjudication"]["decisions"][0][
        "decision"
    ] == "confirmed"

    # ---------------------------------------------------------------
    # 5. Pass Task 1 result into Task 2
    # ---------------------------------------------------------------

    store_path = tmp_path / "hard_cases"

    store = HardCaseStore(
        root_dir=store_path
    )

    record = store.save_case(
        result=judge_result,

        image_path=image_path,

        predictions=predictions,

        ground_truth=ground_truth,

        domain="PCB",

        model_version="integration-test-yolo",

        tags=["integration-test"],
    )

    # ---------------------------------------------------------------
    # 6. Verify persisted case
    # ---------------------------------------------------------------

    assert record.status == "verified_failure"

    assert record.domain == "PCB"

    assert record.image_id == "integration_test_001"

    assert record.failure_types == [
        "missed_detection"
    ]

    assert Path(record.image_path).is_file()

    assert Path(record.annotation_path).is_file()

    assert len(
        record.annotation["confirmed_failures"]
    ) == 1

    # ---------------------------------------------------------------
    # 7. Retrieve case
    # ---------------------------------------------------------------

    retrieved = store.get_case(
        record.case_id
    )

    assert retrieved.case_id == record.case_id

    assert retrieved.annotation["predictions"] == predictions

    assert retrieved.annotation["ground_truth"] == ground_truth

    # ---------------------------------------------------------------
    # 8. Simulate application restart
    # ---------------------------------------------------------------

    reopened_store = HardCaseStore(
        root_dir=store_path
    )

    reopened_record = reopened_store.get_case(
        record.case_id
    )

    assert reopened_record.case_id == record.case_id

    assert reopened_record.status == "verified_failure"

    assert reopened_record.domain == "PCB"

    # ---------------------------------------------------------------
    # 9. Verify artifact integrity
    # ---------------------------------------------------------------

    integrity_report = reopened_store.verify_integrity()

    assert integrity_report.ok is True

    assert integrity_report.checked_cases == 1

    # ---------------------------------------------------------------
    # 10. Delete case and verify cleanup
    # ---------------------------------------------------------------

    image_artifact = Path(
        reopened_record.image_path
    )

    annotation_artifact = Path(
        reopened_record.annotation_path
    )

    assert reopened_store.delete_case(
        record.case_id
    ) is True

    assert not image_artifact.exists()

    assert not annotation_artifact.exists()

    assert reopened_store.list_cases(
        domain="PCB"
    ) == []

    assert reopened_store.verify_integrity().ok is True


# ---------------------------------------------------------------------
# Negative integration test
# ---------------------------------------------------------------------

def test_task1_uncertain_result_is_not_stored(tmp_path):
    """
    Verify that an uncertain VLM decision cannot enter storage.
    """

    image_path = create_test_image(
        tmp_path / "uncertain_image.png"
    )

    predictions = []

    ground_truth = [
        {
            "class_id": 0,

            "bbox_xyxy": [
                180,
                120,
                360,
                340,
            ],
        }
    ]

    # Create an adjudicator that cannot confidently verify the case.
    class UncertainAdjudicator:

        def adjudicate(
            self,
            image_path,
            predictions,
            ground_truth,
            deterministic_analysis,
        ):

            return {
                "status": "uncertain",

                "provider": "mock",

                "model": "integration-test-model",

                "annotation_issue": False,

                "requires_human_review": True,

                "decisions": [
                    {
                        "failure_index": 0,

                        "decision": "uncertain",

                        "reason": (
                            "The visual evidence is insufficient "
                            "to establish whether the object "
                            "is genuinely missing."
                        ),
                    }
                ],
            }

    judge = VLMJudge(
        adjudicator=UncertainAdjudicator()
    )

    judge_result = judge.evaluate(
        image=image_path,
        predictions=predictions,
        ground_truth=ground_truth,
        image_id="uncertain_test_001",
    )

    assert judge_result["status"] == "uncertain"

    store = HardCaseStore(
        root_dir=tmp_path / "hard_cases"
    )

    with pytest.raises(ValidationError):

        store.save_case(
            result=judge_result,

            image_path=image_path,

            predictions=predictions,

            ground_truth=ground_truth,

            domain="PCB",
        )

    assert store.list_cases(
        domain="PCB"
    ) == []