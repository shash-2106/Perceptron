"""Filesystem-backed scenario repository with JSON sidecar metadata."""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ScenarioRepository:
    def __init__(self, root: str | Path = "artifacts/scenarios") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        image_path: str | Path,
        metadata: dict[str, Any],
        *,
        annotation_path: str | Path | None = None,
    ) -> dict[str, Any]:
        source = Path(image_path)
        if not source.is_file():
            raise FileNotFoundError(source)
        scenario_id = metadata.get("scenario_id") or f"scn_{uuid.uuid4().hex[:12]}"
        image_dir = self.root / scenario_id
        image_dir.mkdir(parents=True, exist_ok=True)
        image_destination = image_dir / f"scenario{source.suffix.lower() or '.jpg'}"
        if source.resolve() != image_destination.resolve():
            shutil.copy2(source, image_destination)

        record = {
            **metadata,
            "scenario_id": scenario_id,
            "image_path": image_destination.as_posix(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if annotation_path is not None:
            annotation_source = Path(annotation_path)
            if annotation_source.is_file():
                annotation_destination = image_dir / "candidate_labels.txt"
                shutil.copy2(annotation_source, annotation_destination)
                record["candidate_annotation_path"] = annotation_destination.as_posix()
                record["candidate_annotation_review_required"] = True
        metadata_path = image_dir / "metadata.json"
        record["metadata_path"] = metadata_path.as_posix()
        metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record

    def get(self, scenario_id: str) -> dict[str, Any]:
        if not scenario_id.startswith("scn_"):
            raise ValueError("Invalid scenario ID")
        path = self.root / scenario_id / "metadata.json"
        if not path.is_file():
            raise FileNotFoundError(f"Scenario not found: {scenario_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self, domain: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        records = []
        for metadata_path in self.root.glob("scn_*/metadata.json"):
            try:
                record = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if domain and record.get("domain") != domain:
                continue
            records.append(record)
        records.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return records[:limit]
