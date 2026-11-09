from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------

class StorageError(Exception):
    """Base exception for hard-case storage operations."""


class ValidationError(StorageError):
    """Raised when a hard case fails validation."""


class DuplicateCaseError(StorageError):
    """Raised when an image already exists in the same domain."""


class CaseNotFoundError(StorageError):
    """Raised when a requested hard case does not exist."""


class ArtifactError(StorageError):
    """Raised when an image or annotation artifact operation fails."""


# ---------------------------------------------------------------------
# Validation models
# ---------------------------------------------------------------------

@dataclass
class ValidationCheck:
    """
    Represents the result of one validation guardrail.

    Examples:
        - overall_status
        - decision_integrity
        - failure_references
        - reasoning_quality
        - review_flags
    """

    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HardCaseValidation:
    """
    Result of validating a Task 1 VLM adjudication.

    eligible_for_storage:
        True only when all required guardrails pass.

    confirmed_failures:
        Deterministic failure records individually confirmed by the VLM.

    rejection_reasons:
        Human-readable reasons explaining why validation failed.
    """

    eligible_for_storage: bool

    checks: List[ValidationCheck] = field(default_factory=list)

    confirmed_failures: List[Dict[str, Any]] = field(
        default_factory=list
    )

    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eligible_for_storage": self.eligible_for_storage,
            "checks": [
                check.to_dict()
                for check in self.checks
            ],
            "confirmed_failures": self.confirmed_failures,
            "rejection_reasons": self.rejection_reasons,
        }


# ---------------------------------------------------------------------
# Hard-case record
# ---------------------------------------------------------------------

@dataclass
class HardCaseRecord:
    """
    Represents a persisted hard case.

    Paths are resolved absolute paths when returned by HardCaseStore.
    """

    case_id: str
    image_id: str
    domain: str
    status: str

    failure_types: List[str]

    image_path: str
    annotation_path: str
    image_sha256: str

    created_at: str

    model_version: Optional[str] = None

    tags: List[str] = field(default_factory=list)

    metadata: Dict[str, Any] = field(default_factory=dict)

    annotation: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------
# Integrity verification models
# ---------------------------------------------------------------------

@dataclass
class IntegrityIssue:
    """
    Describes an inconsistency discovered during integrity verification.

    Possible issue types include:
        - missing_image
        - missing_annotation
        - image_hash_mismatch
        - invalid_annotation
        - orphan_image
        - orphan_annotation
    """

    kind: str

    path: Optional[str] = None

    case_id: Optional[str] = None

    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IntegrityReport:
    """
    Summary returned by HardCaseStore.verify_integrity().
    """

    checked_cases: int

    issues: List[IntegrityIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checked_cases": self.checked_cases,
            "ok": self.ok,
            "issues": [
                issue.to_dict()
                for issue in self.issues
            ],
        }