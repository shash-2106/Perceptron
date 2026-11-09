from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .models import (
    ArtifactError,
    CaseNotFoundError,
    DuplicateCaseError,
    HardCaseRecord,
    HardCaseValidation,
    IntegrityIssue,
    IntegrityReport,
    ValidationCheck,
    ValidationError,
)

from .queries import HardCaseRepository


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

ALLOWED_DECISIONS = {
    "confirmed",
    "rejected",
    "uncertain",
}

ALLOWED_FAILURE_TYPES = {
    "missed_detection",
    "false_positive",
    "wrong_class",
    "localization_error",
    "duplicate_detection",
}

GENERIC_REASONS = {
    "yes",
    "no",
    "confirmed",
    "this is a failure",
    "failure",
    "it is a failure",
    "looks like a failure",
    "correct",
}

ANNOTATION_ISSUE_KEYS = (
    "annotation_issue",
    "has_annotation_issue",
    "annotation_problem",
)

HUMAN_REVIEW_KEYS = (
    "requires_human_review",
    "human_review_required",
)


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""

    return datetime.now(timezone.utc).isoformat()


def validate_component(value: str, field_name: str) -> str:
    """
    Validate a domain or other filesystem-independent identifier.

    Prevents path traversal and unsafe directory names.
    """

    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            f"{field_name} must be a non-empty string."
        )

    value = value.strip()

    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", value):
        raise ValidationError(
            f"{field_name} may contain only letters, digits, "
            "periods, underscores, and hyphens."
        )

    return value


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def to_json_safe(value: Any) -> Any:
    """
    Convert common Python and NumPy values into JSON-compatible values.

    This supports:
        - dictionaries
        - lists and tuples
        - NumPy scalar values
        - NumPy arrays

    Unsupported objects raise ValidationError rather than silently
    being converted to strings.
    """

    if value is None or isinstance(
        value,
        (str, int, float, bool)
    ):
        return value

    if isinstance(value, dict):
        return {
            str(key): to_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            to_json_safe(item)
            for item in value
        ]

    if hasattr(value, "item"):
        try:
            return to_json_safe(value.item())
        except Exception:
            pass

    if hasattr(value, "tolist"):
        try:
            return to_json_safe(value.tolist())
        except Exception:
            pass

    raise ValidationError(
        f"Unsupported JSON value type: {type(value).__name__}"
    )


def get_class_id(item: Dict[str, Any]) -> Optional[str]:
    """
    Extract a class identifier.

    Supports the class_id field used by the existing Perceptron
    detection structures. The 'class' fallback is provided for
    compatible external annotation formats.
    """

    value = item.get(
        "class_id",
        item.get("class")
    )

    if value is None:
        return None

    return str(value)


def validate_indices(
    failure: Dict[str, Any],
    field_name: str
) -> List[int]:
    """Extract and validate prediction or ground-truth indices."""

    raw_indices = failure.get(field_name, [])

    if raw_indices is None:
        return []

    if not isinstance(raw_indices, list):
        raise ValidationError(
            f"Failure field '{field_name}' must be a list."
        )

    indices = []

    for index in raw_indices:

        if isinstance(index, bool) or not isinstance(index, int):
            raise ValidationError(
                f"Failure field '{field_name}' contains "
                "a non-integer index."
            )

        indices.append(index)

    return indices


def has_flag(payload: Dict[str, Any], keys: tuple) -> bool:
    """Check whether any supported review/annotation flag is enabled."""

    return any(bool(payload.get(key, False)) for key in keys)


# ---------------------------------------------------------------------
# Hard-case validation
# ---------------------------------------------------------------------

def validate_hard_case(
    result: Dict[str, Any],
    predictions: Sequence[Dict[str, Any]],
    ground_truth: Sequence[Dict[str, Any]],
) -> HardCaseValidation:
    """
    Validate a Task 1 judge result before persistence.

    A hard case is eligible only if:

        1. Overall judge status is verified_failure.
        2. VLM adjudication status is verified_failure.
        3. Decision structure is valid.
        4. Individual failure indices are valid.
        5. Confirmed failures reference valid evidence.
        6. Confirmed decisions have meaningful explanations.
        7. No annotation issue or human-review flag exists.
        8. At least one failure is individually confirmed.

    This is a lightweight quality gate. It does not guarantee that
    the VLM's semantic judgment is correct.
    """

    checks: List[ValidationCheck] = []
    rejection_reasons: List[str] = []

    confirmed_failures: List[Dict[str, Any]] = []

    def add_check(
        name: str,
        passed: bool,
        detail: str,
    ) -> None:

        checks.append(
            ValidationCheck(
                name=name,
                passed=passed,
                detail=detail,
            )
        )

        if not passed:
            rejection_reasons.append(detail)

    # ---------------------------------------------------------------
    # 1. Validate top-level input
    # ---------------------------------------------------------------

    if not isinstance(result, dict):

        return HardCaseValidation(
            eligible_for_storage=False,
            rejection_reasons=[
                "Judge result must be a dictionary."
            ],
        )

    status_valid = (
        result.get("status") == "verified_failure"
    )

    add_check(
        "overall_status",
        status_valid,
        "Judge status must be verified_failure.",
    )

    predictions_valid = (
        isinstance(predictions, (list, tuple))
        and all(
            isinstance(item, dict)
            for item in predictions
        )
    )

    ground_truth_valid = (
        isinstance(ground_truth, (list, tuple))
        and all(
            isinstance(item, dict)
            for item in ground_truth
        )
    )

    evidence_structure_valid = (
        predictions_valid and ground_truth_valid
    )

    add_check(
        "evidence_structure",
        evidence_structure_valid,
        "Predictions and ground truth must be sequences "
        "containing dictionaries.",
    )

    failures = result.get("failures")

    adjudication = result.get("vlm_adjudication")

    adjudication_structure_valid = (
        isinstance(failures, list)
        and isinstance(adjudication, dict)
        and isinstance(adjudication.get("decisions"), list)
    )

    add_check(
        "adjudication_structure",
        adjudication_structure_valid,
        "Missing failure records or VLM decisions.",
    )

    if not (
        status_valid
        and evidence_structure_valid
        and adjudication_structure_valid
    ):

        return HardCaseValidation(
            eligible_for_storage=False,
            checks=checks,
            confirmed_failures=[],
            rejection_reasons=rejection_reasons,
        )

    # ---------------------------------------------------------------
    # 2. Validate overall VLM adjudication status
    # ---------------------------------------------------------------

    adjudication_status_valid = (
        adjudication.get("status") == "verified_failure"
    )

    add_check(
        "adjudication_status",
        adjudication_status_valid,
        "VLM adjudication status must be verified_failure.",
    )

    if not adjudication_status_valid:

        return HardCaseValidation(
            eligible_for_storage=False,
            checks=checks,
            rejection_reasons=rejection_reasons,
        )

    # ---------------------------------------------------------------
    # 3. Validate individual VLM decisions
    # ---------------------------------------------------------------

    decisions = adjudication["decisions"]

    decisions_by_index: Dict[int, Dict[str, Any]] = {}

    decision_structure_valid = True

    for decision in decisions:

        if not isinstance(decision, dict):

            decision_structure_valid = False

            rejection_reasons.append(
                "A VLM decision is not a dictionary."
            )

            continue

        failure_index = decision.get("failure_index")

        decision_value = decision.get("decision")

        reason = decision.get("reason")

        if (
            isinstance(failure_index, bool)
            or not isinstance(failure_index, int)
        ):

            decision_structure_valid = False

            rejection_reasons.append(
                "A VLM decision contains an invalid failure_index."
            )

            continue

        if failure_index in decisions_by_index:

            decision_structure_valid = False

            rejection_reasons.append(
                f"Duplicate decision for failure index "
                f"{failure_index}."
            )

            continue

        if decision_value not in ALLOWED_DECISIONS:

            decision_structure_valid = False

            rejection_reasons.append(
                f"Invalid decision value at failure index "
                f"{failure_index}."
            )

            continue

        if not isinstance(reason, str):

            decision_structure_valid = False

            rejection_reasons.append(
                f"Missing reasoning text for failure index "
                f"{failure_index}."
            )

            continue

        decisions_by_index[failure_index] = decision

    indices_in_range = (
        decision_structure_valid
        and all(
            0 <= index < len(failures)
            for index in decisions_by_index
        )
    )

    decision_integrity_valid = (
        decision_structure_valid and indices_in_range
    )

    add_check(
        "decision_integrity",
        decision_integrity_valid,
        "VLM decisions contain malformed, duplicate, "
        "or out-of-range failure indices.",
    )

    if not decision_integrity_valid:

        return HardCaseValidation(
            eligible_for_storage=False,
            checks=checks,
            rejection_reasons=rejection_reasons,
        )

    # ---------------------------------------------------------------
    # 4. Validate confirmed failures
    # ---------------------------------------------------------------

    evidence_valid = True
    reasoning_valid = True

    for failure_index, failure in enumerate(failures):

        if not isinstance(failure, dict):

            evidence_valid = False

            rejection_reasons.append(
                f"Failure record {failure_index} is not a dictionary."
            )

            continue

        decision = decisions_by_index.get(failure_index)

        # Rejected and uncertain candidates are not stored.
        if (
            decision is None
            or decision["decision"] != "confirmed"
        ):
            continue

        error_type = failure.get("error_type")

        if error_type not in ALLOWED_FAILURE_TYPES:

            evidence_valid = False

            rejection_reasons.append(
                f"Unsupported failure type at index {failure_index}."
            )

            continue

        try:

            prediction_indices = validate_indices(
                failure,
                "prediction_indices",
            )

            ground_truth_indices = validate_indices(
                failure,
                "ground_truth_indices",
            )

        except ValidationError as exc:

            evidence_valid = False
            rejection_reasons.append(str(exc))

            continue

        # -----------------------------------------------------------
        # Validate index ranges
        # -----------------------------------------------------------

        prediction_refs_valid = all(
            0 <= index < len(predictions)
            for index in prediction_indices
        )

        ground_truth_refs_valid = all(
            0 <= index < len(ground_truth)
            for index in ground_truth_indices
        )

        if not prediction_refs_valid or not ground_truth_refs_valid:

            evidence_valid = False

            rejection_reasons.append(
                f"Invalid prediction or ground-truth references "
                f"in failure {failure_index}."
            )

            continue

        # -----------------------------------------------------------
        # Validate failure-specific reference structure
        # -----------------------------------------------------------

        references_consistent = True

        if error_type == "missed_detection":

            references_consistent = (
                len(prediction_indices) == 0
                and len(ground_truth_indices) >= 1
            )

        elif error_type == "false_positive":

            references_consistent = (
                len(prediction_indices) >= 1
                and len(ground_truth_indices) == 0
            )

        elif error_type in {
            "wrong_class",
            "localization_error",
        }:

            references_consistent = (
                len(prediction_indices) >= 1
                and len(ground_truth_indices) >= 1
            )

        elif error_type == "duplicate_detection":

            # Duplicate-detection structures can vary depending
            # on the matcher implementation. Require at least one
            # prediction and one GT reference, without assuming
            # that every duplicate record contains two prediction
            # indices.
            references_consistent = (
                len(prediction_indices) >= 1
                and len(ground_truth_indices) >= 1
            )

        if not references_consistent:

            evidence_valid = False

            rejection_reasons.append(
                f"Inconsistent evidence references for "
                f"{error_type} at failure {failure_index}."
            )

            continue

        # -----------------------------------------------------------
        # Validate reasoning quality
        # -----------------------------------------------------------

        reason = decision["reason"].strip()

        normalized_reason = re.sub(
            r"\s+",
            " ",
            reason.lower(),
        ).strip(" .!?")

        if (
            len(reason) < 20
            or normalized_reason in GENERIC_REASONS
        ):

            reasoning_valid = False

            rejection_reasons.append(
                f"VLM reasoning for failure {failure_index} "
                "is too short or generic."
            )

            continue

        # -----------------------------------------------------------
        # Accept this individual failure as eligible
        # -----------------------------------------------------------

        confirmed_failure = to_json_safe(failure)

        confirmed_failure.update({
            "failure_index": failure_index,
            "vlm_decision": "confirmed",
            "vlm_reason": reason,
        })

        confirmed_failures.append(confirmed_failure)

    add_check(
        "failure_references",
        evidence_valid,
        "One or more confirmed failures have inconsistent "
        "evidence references.",
    )

    add_check(
        "reasoning_quality",
        reasoning_valid,
        "One or more confirmed decisions have insufficient "
        "reasoning.",
    )

    # ---------------------------------------------------------------
    # 5. Annotation and human-review flags
    # ---------------------------------------------------------------

    annotation_issue = has_flag(
        adjudication,
        ANNOTATION_ISSUE_KEYS,
    )

    human_review_required = (
        has_flag(adjudication, HUMAN_REVIEW_KEYS)
        or bool(result.get("requires_human_review", False))
    )

    review_flags_clear = (
        not annotation_issue
        and not human_review_required
    )

    add_check(
        "review_flags",
        review_flags_clear,
        "Annotation issue or human-review flag detected.",
    )

    # ---------------------------------------------------------------
    # 6. At least one confirmed failure must exist
    # ---------------------------------------------------------------

    confirmed_failures_exist = (
        len(confirmed_failures) > 0
    )

    add_check(
        "confirmed_failures_present",
        confirmed_failures_exist,
        "No individually confirmed failures are eligible "
        "for storage.",
    )

    # ---------------------------------------------------------------
    # 7. Final decision
    # ---------------------------------------------------------------

    eligible = (
        status_valid
        and evidence_structure_valid
        and adjudication_structure_valid
        and adjudication_status_valid
        and decision_integrity_valid
        and evidence_valid
        and reasoning_valid
        and review_flags_clear
        and confirmed_failures_exist
        and len(rejection_reasons) == 0
    )

    return HardCaseValidation(
        eligible_for_storage=eligible,
        checks=checks,
        confirmed_failures=confirmed_failures,
        rejection_reasons=rejection_reasons,
    )


# ---------------------------------------------------------------------
# HardCaseStore
# ---------------------------------------------------------------------

class HardCaseStore:
    """
    Persistent hard-case storage.

    Architecture:
        - SQLite stores structured metadata.
        - Filesystem stores images and annotation JSON.
        - SHA-256 identifies duplicate images.
        - VLM validation is repeated internally before persistence.
    """

    def __init__(
        self,
        root_dir: str | Path = "data/hard_cases",
    ):

        self.root_dir = Path(
            root_dir
        ).expanduser().resolve()

        self.images_dir = self.root_dir / "images"

        self.annotations_dir = self.root_dir / "annotations"

        self.temp_dir = self.root_dir / ".tmp"

        for directory in (
            self.images_dir,
            self.annotations_dir,
            self.temp_dir,
        ):

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

        self.repository = HardCaseRepository(
            self.root_dir / "hard_cases.db"
        )

    # -----------------------------------------------------------------
    # Save case
    # -----------------------------------------------------------------

    def save_case(
        self,
        result: Dict[str, Any],
        image_path: str | Path,
        predictions: Sequence[Dict[str, Any]],
        ground_truth: Sequence[Dict[str, Any]],
        domain: str,
        model_version: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        validation: Optional[HardCaseValidation] = None,
    ) -> HardCaseRecord:
        """
        Validate and persist a hard case.

        The validation parameter is retained for API flexibility and
        audit integration. It is never trusted as an authorization
        to store a case. Validation is always performed again here.
        """

        domain = validate_component(
            domain,
            "domain",
        )

        source = Path(
            image_path
        ).expanduser().resolve()

        if not source.is_file():

            raise ValidationError(
                f"Image does not exist or is not a file: {source}"
            )

        # -----------------------------------------------------------
        # Re-run validation inside the storage boundary
        # -----------------------------------------------------------

        fresh_validation = validate_hard_case(
            result=result,
            predictions=predictions,
            ground_truth=ground_truth,
        )

        if not fresh_validation.eligible_for_storage:

            raise ValidationError(
                "Hard case failed validation: "
                + "; ".join(
                    fresh_validation.rejection_reasons
                )
            )

        # -----------------------------------------------------------
        # Validate metadata and tags
        # -----------------------------------------------------------

        tags_list = []

        for tag in tags or []:

            if not isinstance(tag, str) or not tag.strip():

                raise ValidationError(
                    "Every tag must be a non-empty string."
                )

            tags_list.append(tag.strip())

        metadata_dict = to_json_safe(
            metadata or {}
        )

        predictions_json = to_json_safe(
            list(predictions)
        )

        ground_truth_json = to_json_safe(
            list(ground_truth)
        )

        # -----------------------------------------------------------
        # Calculate image hash and detect duplicates
        # -----------------------------------------------------------

        image_hash = calculate_sha256(source)

        duplicate_id = self.repository.find_duplicate(
            domain,
            image_hash,
        )

        if duplicate_id:

            raise DuplicateCaseError(
                f"Image already exists in domain '{domain}' "
                f"under case ID {duplicate_id}."
            )

        # -----------------------------------------------------------
        # Generate case identity and artifact paths
        # -----------------------------------------------------------

        case_id = str(uuid.uuid4())

        image_extension = source.suffix.lower() or ".bin"

        image_filename = (
            f"{case_id}{image_extension}"
        )

        image_relative_path = (
            f"images/{image_filename}"
        )

        annotation_relative_path = (
            f"annotations/{case_id}.json"
        )

        image_final_path = (
            self.root_dir / image_relative_path
        )

        annotation_final_path = (
            self.root_dir / annotation_relative_path
        )

        image_temp_path = (
            self.temp_dir / f"{case_id}.image.tmp"
        )

        annotation_temp_path = (
            self.temp_dir / f"{case_id}.json.tmp"
        )

        # -----------------------------------------------------------
        # Recompute failure types from confirmed failures only
        # -----------------------------------------------------------

        failure_types = sorted({
            failure["error_type"]
            for failure in fresh_validation.confirmed_failures
        })

        failure_counts: Dict[str, int] = {}

        for failure in fresh_validation.confirmed_failures:

            error_type = failure["error_type"]

            failure_counts[error_type] = (
                failure_counts.get(error_type, 0) + 1
            )

        image_id = str(
            result.get("image_id") or source.stem
        )

        created_at = utc_now()

        adjudication = to_json_safe(
            result.get("vlm_adjudication")
        )

        # -----------------------------------------------------------
        # Build annotation payload
        # -----------------------------------------------------------

        annotation = {
            "schema_version": 1,

            "case_id": case_id,

            "image_id": image_id,

            "domain": domain,

            "status": "verified_failure",

            "image": {
                "path": image_relative_path,
                "sha256": image_hash,
            },

            "model_version": model_version,

            "predictions": predictions_json,

            "ground_truth": ground_truth_json,

            "confirmed_failures": (
                fresh_validation.confirmed_failures
            ),

            "failure_types": failure_types,

            "failure_counts": failure_counts,

            "matching_config": to_json_safe(
                result.get("matching_config", {})
            ),

            "vlm_adjudication": adjudication,

            "storage_validation": (
                fresh_validation.to_dict()
            ),

            "tags": tags_list,

            "metadata": metadata_dict,

            "created_at": created_at,
        }

        # -----------------------------------------------------------
        # Collect class IDs for indexed queries
        # -----------------------------------------------------------

        class_rows = set()

        for prediction in predictions:

            class_id = get_class_id(prediction)

            if class_id is not None:

                class_rows.add(
                    (class_id, "prediction")
                )

        for annotation_item in ground_truth:

            class_id = get_class_id(annotation_item)

            if class_id is not None:

                class_rows.add(
                    (class_id, "ground_truth")
                )

        # -----------------------------------------------------------
        # Build database record
        # -----------------------------------------------------------

        database_row = {
            "case_id": case_id,

            "image_id": image_id,

            "domain": domain,

            "status": "verified_failure",

            "failure_types": failure_types,

            "image_path": image_relative_path,

            "annotation_path": annotation_relative_path,

            "image_sha256": image_hash,

            "created_at": created_at,

            "model_version": model_version,

            "tags": tags_list,

            "metadata": metadata_dict,
        }

        # -----------------------------------------------------------
        # Persist artifacts and database record
        # -----------------------------------------------------------

        try:

            # Copy the original image; never move or modify it.
            shutil.copy2(
                source,
                image_temp_path,
            )

            # Verify copied image integrity.
            copied_hash = calculate_sha256(
                image_temp_path
            )

            if copied_hash != image_hash:

                raise ArtifactError(
                    "Copied image SHA-256 does not match source."
                )

            # Write annotation JSON to a temporary file.
            annotation_temp_path.write_text(
                json.dumps(
                    annotation,
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

            # Move temporary artifacts to final locations.
            os.replace(
                image_temp_path,
                image_final_path,
            )

            os.replace(
                annotation_temp_path,
                annotation_final_path,
            )

            # Insert metadata only after artifacts exist.
            self.repository.insert_case(
                database_row,
                sorted(class_rows),
            )

        except Exception:

            # Compensating cleanup if any persistence step fails.
            for path in (
                image_temp_path,
                annotation_temp_path,
                image_final_path,
                annotation_final_path,
            ):

                try:

                    if path.exists():
                        path.unlink()

                except OSError:
                    pass

            raise

        return self.get_case(case_id)

    # -----------------------------------------------------------------
    # Retrieve case
    # -----------------------------------------------------------------

    def get_case(
        self,
        case_id: str,
    ) -> HardCaseRecord:
        """Retrieve case metadata and its annotation payload."""

        row = self.repository.get_row(
            case_id
        )

        if row is None:

            raise CaseNotFoundError(
                f"Hard case not found: {case_id}"
            )

        annotation_path = (
            self.root_dir / row["annotation_path"]
        )

        annotation = None

        if annotation_path.is_file():

            try:

                annotation = json.loads(
                    annotation_path.read_text(
                        encoding="utf-8"
                    )
                )

            except (
                OSError,
                json.JSONDecodeError,
            ) as exc:

                raise ArtifactError(
                    f"Could not read annotation for case "
                    f"{case_id}: {exc}"
                ) from exc

        return HardCaseRecord(
            case_id=row["case_id"],

            image_id=row["image_id"],

            domain=row["domain"],

            status=row["status"],

            failure_types=json.loads(
                row["failure_types_json"]
            ),

            image_path=str(
                self.root_dir / row["image_path"]
            ),

            annotation_path=str(
                annotation_path
            ),

            image_sha256=row["image_sha256"],

            created_at=row["created_at"],

            model_version=row["model_version"],

            tags=json.loads(
                row["tags_json"]
            ),

            metadata=json.loads(
                row["metadata_json"]
            ),

            annotation=annotation,
        )

    # -----------------------------------------------------------------
    # List cases
    # -----------------------------------------------------------------

    def list_cases(
        self,
        domain: Optional[str] = None,
        failure_type: Optional[str] = None,
        class_id: Optional[Any] = None,
        tag: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[HardCaseRecord]:
        """
        List cases using optional filters.

        Supported filters:
            domain
            failure_type
            class_id
            tag

        Pagination:
            limit: 1 to 1000
            offset: non-negative integer
        """

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
        ):

            raise ValidationError(
                "limit must be an integer between 1 and 1000."
            )

        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
        ):

            raise ValidationError(
                "offset must be a non-negative integer."
            )

        rows = self.repository.list_rows(
            domain=domain,
            failure_type=failure_type,
            class_id=class_id,
            tag=tag,
            limit=limit,
            offset=offset,
        )

        return [
            self.get_case(row["case_id"])
            for row in rows
        ]

    # -----------------------------------------------------------------
    # Delete case
    # -----------------------------------------------------------------

    def delete_case(
        self,
        case_id: str,
    ) -> bool:
        """
        Delete a case and its associated artifacts.

        The database record is removed first. If filesystem cleanup
        fails, ArtifactError reports the remaining artifact paths.
        """

        row = self.repository.get_row(
            case_id
        )

        if row is None:
            return False

        self.repository.delete_row(
            case_id
        )

        cleanup_errors = []

        for relative_path in (
            row["image_path"],
            row["annotation_path"],
        ):

            path = self.root_dir / relative_path

            try:

                if path.exists():
                    path.unlink()

            except OSError as exc:

                cleanup_errors.append(
                    f"{path}: {exc}"
                )

        if cleanup_errors:

            raise ArtifactError(
                "Database record was deleted, but artifact "
                "cleanup failed: "
                + "; ".join(cleanup_errors)
            )

        return True

    # -----------------------------------------------------------------
    # Integrity verification
    # -----------------------------------------------------------------

    def verify_integrity(self) -> IntegrityReport:
        """
        Verify database references and filesystem artifacts.

        Checks:
            - Missing images
            - Missing annotations
            - Image hash mismatches
            - Invalid annotation JSON
            - Annotation case ID mismatches
            - Orphaned images
            - Orphaned annotations
        """

        rows = self.repository.all_rows()

        issues: List[IntegrityIssue] = []

        indexed_images = set()
        indexed_annotations = set()

        for row in rows:

            image_path = (
                self.root_dir / row["image_path"]
            )

            annotation_path = (
                self.root_dir / row["annotation_path"]
            )

            indexed_images.add(
                image_path.resolve()
            )

            indexed_annotations.add(
                annotation_path.resolve()
            )

            # -------------------------------------------------------
            # Check image
            # -------------------------------------------------------

            if not image_path.is_file():

                issues.append(
                    IntegrityIssue(
                        kind="missing_image",
                        path=row["image_path"],
                        case_id=row["case_id"],
                        detail=(
                            "Database references an image "
                            "that does not exist."
                        ),
                    )
                )

            else:

                try:

                    actual_hash = calculate_sha256(
                        image_path
                    )

                    if actual_hash != row["image_sha256"]:

                        issues.append(
                            IntegrityIssue(
                                kind="image_hash_mismatch",
                                path=row["image_path"],
                                case_id=row["case_id"],
                                detail=(
                                    f"Expected {row['image_sha256']}, "
                                    f"got {actual_hash}."
                                ),
                            )
                        )

                except OSError as exc:

                    issues.append(
                        IntegrityIssue(
                            kind="image_read_error",
                            path=row["image_path"],
                            case_id=row["case_id"],
                            detail=str(exc),
                        )
                    )

            # -------------------------------------------------------
            # Check annotation
            # -------------------------------------------------------

            if not annotation_path.is_file():

                issues.append(
                    IntegrityIssue(
                        kind="missing_annotation",
                        path=row["annotation_path"],
                        case_id=row["case_id"],
                        detail=(
                            "Database references an annotation "
                            "that does not exist."
                        ),
                    )
                )

            else:

                try:

                    payload = json.loads(
                        annotation_path.read_text(
                            encoding="utf-8"
                        )
                    )

                    if payload.get("case_id") != row["case_id"]:

                        issues.append(
                            IntegrityIssue(
                                kind="annotation_case_id_mismatch",
                                path=row["annotation_path"],
                                case_id=row["case_id"],
                                detail=(
                                    "Annotation case_id does not "
                                    "match database case_id."
                                ),
                            )
                        )

                except (
                    OSError,
                    json.JSONDecodeError,
                ) as exc:

                    issues.append(
                        IntegrityIssue(
                            kind="invalid_annotation",
                            path=row["annotation_path"],
                            case_id=row["case_id"],
                            detail=str(exc),
                        )
                    )

        # -----------------------------------------------------------
        # Detect orphaned images
        # -----------------------------------------------------------

        for path in self.images_dir.iterdir():

            if (
                path.is_file()
                and path.resolve() not in indexed_images
            ):

                issues.append(
                    IntegrityIssue(
                        kind="orphan_image",
                        path=str(
                            path.relative_to(self.root_dir)
                        ),
                        detail=(
                            "Image file is not referenced "
                            "by the database."
                        ),
                    )
                )

        # -----------------------------------------------------------
        # Detect orphaned annotations
        # -----------------------------------------------------------

        for path in self.annotations_dir.iterdir():

            if (
                path.is_file()
                and path.resolve() not in indexed_annotations
            ):

                issues.append(
                    IntegrityIssue(
                        kind="orphan_annotation",
                        path=str(
                            path.relative_to(self.root_dir)
                        ),
                        detail=(
                            "Annotation file is not referenced "
                            "by the database."
                        ),
                    )
                )

        return IntegrityReport(
            checked_cases=len(rows),
            issues=issues,
        )