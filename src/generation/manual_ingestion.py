"""
Manual Ingestion Backend for NVIDIA Cosmos Web Playground Outputs.
Allows researchers to manually generate scenario rollouts using NVIDIA's web UI,
drop the outputs into the repository, and ingest them directly into the evaluation pipeline.
"""

import os
import shutil
import json
from pathlib import Path
from typing import Dict, Any, Optional
from src.generation.base import BaseScenarioGenerator

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class ManualCosmosIngestor(BaseScenarioGenerator):
    """
    Ingests video/image assets generated interactively via the NVIDIA Cosmos web UI.
    Extracts evaluation frames, pairs with source annotations, and logs verification metadata.
    """

    def __init__(self, manual_dir: str = "outputs/manual_cosmos"):
        self.manual_dir = Path(manual_dir)
        self.manual_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        image_path: str,
        condition: str,
        domain: str = "driving",
        output_dir: Optional[str] = None,
        severity: float = 0.5,
        manual_artifact_path: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        img_p = Path(image_path)
        out_dir = Path(output_dir or "outputs/manual_ingestion") / domain / condition.lower().replace(" ", "_")
        out_dir.mkdir(parents=True, exist_ok=True)

        target_frame_path = out_dir / f"{img_p.stem}_{condition.lower().replace(' ', '_')}.png"

        # Check if an artifact was provided or search manual directory
        artifact = None
        if manual_artifact_path and Path(manual_artifact_path).exists():
            artifact = Path(manual_artifact_path)
        else:
            # Look for matching artifact in manual_dir
            candidates = list(self.manual_dir.glob(f"{img_p.stem}*")) + list(self.manual_dir.glob(f"*{condition}*"))
            if candidates:
                artifact = candidates[0]

        if artifact is None:
            # Return placeholder / mock status indicating manual artifact is awaited
            note = (
                f"No manual Cosmos UI export found for '{img_p.stem}' under '{condition}'. "
                f"To ingest: generate in the NVIDIA Cosmos web playground, save .mp4/.png to "
                f"'{self.manual_dir}/', and re-run ingestion."
            )
            return {
                "status": "awaiting_manual_input",
                "backend": "manual_ingestion",
                "domain": domain,
                "condition": condition,
                "source_image": str(img_p),
                "output_image": None,
                "output_video": None,
                "annotation_status": "unverified",
                "annotation_note": note,
                "metadata": {"manual_dir": str(self.manual_dir)}
            }

        # Process artifact (video vs image)
        video_out = None
        if artifact.suffix.lower() in (".mp4", ".mov", ".avi", ".webm"):
            video_out = str(artifact)
            self._extract_frame(artifact, target_frame_path)
        else:
            shutil.copy2(artifact, target_frame_path)

        # Copy matching YOLO label if found in source dataset
        self._pair_annotation(img_p, out_dir, target_frame_path.stem)

        annotation_note = (
            "CAUTION REGARDING GENERATIVE OUTPUT ANNOTATIONS: "
            "Generative world models (NVIDIA Cosmos 3) synthesize novel pixel content that frequently "
            "deforms object boundaries, introduces hallucinated artifacts, or shifts vehicle/defect positions. "
            "Original bounding box labels are paired for comparative reference only and MUST be manually "
            "or model-judged before reporting rigorous precision/recall metrics."
        )

        return {
            "status": "success",
            "backend": "manual_ingestion",
            "domain": domain,
            "condition": condition,
            "source_image": str(img_p),
            "output_image": str(target_frame_path),
            "output_video": video_out,
            "annotation_status": "geometry_perturbed",
            "annotation_note": annotation_note,
            "metadata": {
                "manual_artifact_source": str(artifact),
                "source_dimensions": str(img_p)
            }
        }

    def _extract_frame(self, video_path: Path, output_frame_path: Path) -> bool:
        """Extract first representative frame from video."""
        if HAS_CV2:
            cap = cv2.VideoCapture(str(video_path))
            ret, frame = cap.read()
            if ret and frame is not None:
                cv2.imwrite(str(output_frame_path), frame)
                cap.release()
                return True
            cap.release()

        # ffmpeg CLI fallback
        ret = os.system(f"ffmpeg -y -i '{video_path}' -vframes 1 -q:v 2 '{output_frame_path}' >/dev/null 2>&1")
        return ret == 0 and output_frame_path.exists()

    def _pair_annotation(self, img_path: Path, out_dir: Path, target_stem: str):
        """Attempt to locate and pair YOLO label file."""
        # Find corresponding label in labels/ directory
        parts = list(img_path.parts)
        if "images" in parts:
            idx = parts.index("images")
            label_parts = list(parts)
            label_parts[idx] = "labels"
            label_path = Path(*label_parts).with_suffix(".txt")
            if label_path.exists():
                out_label_dir = out_dir.parent.parent / "labels" / out_dir.parent.name / out_dir.name
                out_label_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(label_path, out_label_dir / f"{target_stem}.txt")

