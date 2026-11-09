
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.storage.models import HardCaseRecord


# ---------------------------------------------------------------------
# Dataset query
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetQuery:
    """
    Defines the criteria used to retrieve hard cases for a dataset.

    All populated filter categories are combined using AND semantics.

    Within a filter category:
        - failure_types: OR semantics
        - ground_truth_class_ids: OR semantics
        - tags: controlled by tag_match

    Attributes:
        domain:
            Exact domain identifier, e.g. "PCB".

        failure_types:
            Select cases containing at least one requested failure type.

        ground_truth_class_ids:
            Select cases containing at least one requested class
            in their ground-truth annotations.

        tags:
            Tags used to select cases.

        tag_match:
            "all": a case must contain every requested tag.
            "any": a case must contain at least one requested tag.

        model_version:
            Exact model version associated with the hard case.
    """

    domain: Optional[str] = None

    failure_types: Tuple[str, ...] = field(default_factory=tuple)

    ground_truth_class_ids: Tuple[str, ...] = field(
        default_factory=tuple
    )

    tags: Tuple[str, ...] = field(default_factory=tuple)

    tag_match: str = "all"

    model_version: Optional[str] = None

    def __post_init__(self) -> None:
        # Normalize collection inputs to immutable tuples.
        for field_name in (
            "failure_types",
            "ground_truth_class_ids",
            "tags",
        ):
            raw_value = getattr(self, field_name)

            if isinstance(raw_value, str):
                raise ValueError(
                    f"{field_name} must be a sequence of strings, "
                    "not a single string."
                )

            try:
                normalized = tuple(
                    str(value).strip()
                    for value in raw_value
                )
            except TypeError as exc:
                raise ValueError(
                    f"{field_name} must be an iterable of strings."
                ) from exc

            if any(not value for value in normalized):
                raise ValueError(
                    f"{field_name} cannot contain empty values."
                )

            if len(normalized) != len(set(normalized)):
                raise ValueError(
                    f"{field_name} cannot contain duplicates."
                )

            object.__setattr__(
                self,
                field_name,
                normalized,
            )

        # Validate optional exact-match filters.
        for field_name in ("domain", "model_version"):
            value = getattr(self, field_name)

            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"{field_name} must be a non-empty string "
                        "or None."
                    )

                object.__setattr__(
                    self,
                    field_name,
                    value.strip(),
                )

        # Validate tag matching strategy.
        if self.tag_match not in {"all", "any"}:
            raise ValueError(
                "tag_match must be either 'all' or 'any'."
            )

        if self.tags and self.tag_match not in {"all", "any"}:
            raise ValueError(
                "A valid tag matching strategy is required."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible representation of the query."""

        return {
            "domain": self.domain,
            "failure_types": list(self.failure_types),
            "ground_truth_class_ids": list(
                self.ground_truth_class_ids
            ),
            "tags": list(self.tags),
            "tag_match": self.tag_match,
            "model_version": self.model_version,
        }


# ---------------------------------------------------------------------
# Dataset selection
# ---------------------------------------------------------------------

@dataclass
class DatasetSelection:
    """
    Represents a curated collection of hard cases.

    This object is the output of the curation stage.

    It does not modify stored hard cases or create dataset files.
    The selected records can subsequently be passed to the splitter
    and exporter.

    Attributes:
        query:
            Criteria used to produce this selection.

        cases:
            Hard-case records satisfying the query.

        total_scanned:
            Number of stored records examined during retrieval.
    """

    query: DatasetQuery

    cases: List[HardCaseRecord] = field(default_factory=list)

    total_scanned: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.query, DatasetQuery):
            raise ValueError(
                "query must be a DatasetQuery instance."
            )

        if not isinstance(self.cases, list):
            raise ValueError(
                "cases must be a list of HardCaseRecord objects."
            )

        if any(
            not isinstance(case, HardCaseRecord)
            for case in self.cases
        ):
            raise ValueError(
                "Every selected case must be a HardCaseRecord."
            )

        if (
            isinstance(self.total_scanned, bool)
            or not isinstance(self.total_scanned, int)
            or self.total_scanned < 0
        ):
            raise ValueError(
                "total_scanned must be a non-negative integer."
            )

        if self.total_scanned < len(self.cases):
            raise ValueError(
                "total_scanned cannot be smaller than "
                "the number of selected cases."
            )

        case_ids = [
            case.case_id
            for case in self.cases
        ]

        if len(case_ids) != len(set(case_ids)):
            raise ValueError(
                "Dataset selection contains duplicate case IDs."
            )

    @property
    def sample_count(self) -> int:
        """Number of cases selected for the dataset."""

        return len(self.cases)

    @property
    def case_ids(self) -> List[str]:
        """Return the selected case IDs in selection order."""

        return [
            case.case_id
            for case in self.cases
        ]

    def to_dict(self) -> Dict[str, Any]:
        """
        Return a lightweight selection summary.

        Full annotation payloads are intentionally excluded.
        They remain accessible through self.cases.
        """

        return {
            "query": self.query.to_dict(),
            "sample_count": self.sample_count,
            "total_scanned": self.total_scanned,
            "case_ids": self.case_ids,
        }
