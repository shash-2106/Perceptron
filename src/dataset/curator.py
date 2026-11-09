
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from src.storage import HardCaseStore, HardCaseRecord
from src.storage.models import ValidationError

from .models import DatasetQuery, DatasetSelection


class DatasetCurationError(Exception):
    """Raised when dataset curation cannot be completed safely."""


class DatasetCurator:
    """
    Retrieves and curates verified hard cases from HardCaseStore.

    Responsibilities:
        - Retrieve stored hard cases using pagination.
        - Apply combined dataset filters.
        - Filter classes using ground-truth annotations only.
        - Validate annotation availability and structure.
        - Return a DatasetSelection without modifying stored data.

    Filter semantics:
        - Different filter categories use AND semantics.
        - Multiple failure types use OR semantics.
        - Multiple ground-truth classes use OR semantics.
        - Tags use the configured 'all' or 'any' strategy.
    """

    def __init__(
        self,
        store: HardCaseStore,
        page_size: int = 200,
    ) -> None:

        if not isinstance(store, HardCaseStore):
            raise ValueError(
                "store must be an instance of HardCaseStore."
            )

        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or not 1 <= page_size <= 1000
        ):
            raise ValueError(
                "page_size must be an integer between 1 and 1000."
            )

        self.store = store
        self.page_size = page_size

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def curate(
        self,
        query: DatasetQuery,
    ) -> DatasetSelection:
        """
        Retrieve hard cases matching the supplied query.

        The method scans the relevant stored records in pages.

        Returns:
            DatasetSelection containing matching HardCaseRecord objects.

        Raises:
            ValueError:
                If the query is invalid.

            DatasetCurationError:
                If stored annotation data is malformed or unavailable.
        """

        if not isinstance(query, DatasetQuery):
            raise ValueError(
                "query must be a DatasetQuery instance."
            )

        cases: List[HardCaseRecord] = []
        total_scanned = 0
        offset = 0

        # -------------------------------------------------------------
        # Retrieve records from storage
        # -------------------------------------------------------------

        while True:

            try:
                batch = self.store.list_cases(
                    domain=query.domain,
                    limit=self.page_size,
                    offset=offset,
                )

            except ValidationError as exc:
                raise DatasetCurationError(
                    f"Could not retrieve hard cases: {exc}"
                ) from exc

            total_scanned += len(batch)

            for case in batch:

                if self._matches(case, query):
                    cases.append(case)

            # A short page means there are no further records.
            if len(batch) < self.page_size:
                break

            offset += self.page_size

        return DatasetSelection(
            query=query,
            cases=cases,
            total_scanned=total_scanned,
        )

    # -----------------------------------------------------------------
    # Filter evaluation
    # -----------------------------------------------------------------

    def _matches(
        self,
        case: HardCaseRecord,
        query: DatasetQuery,
    ) -> bool:
        """
        Determine whether a hard case satisfies all query filters.
        """

        # -------------------------------------------------------------
        # Failure-type filter
        # -------------------------------------------------------------

        if query.failure_types:

            case_failure_types = set(
                case.failure_types or []
            )

            if not case_failure_types.intersection(
                query.failure_types
            ):
                return False

        # -------------------------------------------------------------
        # Ground-truth class filter
        # -------------------------------------------------------------

        if query.ground_truth_class_ids:

            ground_truth_classes = self._get_ground_truth_classes(
                case
            )

            if not ground_truth_classes.intersection(
                query.ground_truth_class_ids
            ):
                return False

        # -------------------------------------------------------------
        # Tag filter
        # -------------------------------------------------------------

        if query.tags:

            case_tags = set(
                case.tags or []
            )

            requested_tags = set(
                query.tags
            )

            if query.tag_match == "all":

                if not requested_tags.issubset(case_tags):
                    return False

            elif query.tag_match == "any":

                if not requested_tags.intersection(case_tags):
                    return False

        # -------------------------------------------------------------
        # Model-version filter
        # -------------------------------------------------------------

        if query.model_version is not None:

            if case.model_version != query.model_version:
                return False

        return True

    # -----------------------------------------------------------------
    # Ground-truth class extraction
    # -----------------------------------------------------------------

    def _get_ground_truth_classes(
        self,
        case: HardCaseRecord,
    ) -> Set[str]:
        """
        Extract class IDs exclusively from ground-truth annotations.

        The stored annotation payload has the following structure:

            {
                "predictions": [...],
                "ground_truth": [...]
            }

        Predictions are deliberately ignored.

        Raises:
            DatasetCurationError:
                If the annotation is missing or malformed.
        """

        if not isinstance(case.annotation, dict):

            raise DatasetCurationError(
                f"Case {case.case_id} has no valid annotation payload."
            )

        ground_truth = case.annotation.get("ground_truth")

        if not isinstance(ground_truth, list):

            raise DatasetCurationError(
                f"Case {case.case_id} has an invalid "
                "ground_truth annotation field."
            )

        class_ids: Set[str] = set()

        for index, item in enumerate(ground_truth):

            if not isinstance(item, dict):

                raise DatasetCurationError(
                    f"Case {case.case_id}: ground-truth "
                    f"annotation {index} is not a dictionary."
                )

            class_id = item.get(
                "class_id",
                item.get("class"),
            )

            if class_id is None:
                raise DatasetCurationError(
                    f"Case {case.case_id}: ground-truth "
                    f"annotation {index} has no class ID."
                )

            class_ids.add(str(class_id))

        return class_ids
