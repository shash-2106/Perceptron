"""Provider-agnostic VLM judge orchestration for perception hard cases.

The deterministic matcher establishes candidate errors. A VLM adapter can
then inspect the original image and the structured evidence. The VLM is not
permitted to rewrite ground truth; it can only confirm, reject, or defer a
candidate failure for human review.
"""
from __future__ import annotations

from pathlib import Path
import base64
import json
import mimetypes
import os
from typing import Any, Dict, Optional, Protocol, Sequence

import requests

from .matching import match_detections


class VLMAdjudicator(Protocol):
    """Adapter contract implemented by an OpenAI/NVIDIA/local VLM client."""

    def adjudicate(
        self,
        image_path: str,
        predictions: Sequence[Dict[str, Any]],
        ground_truth: Sequence[Dict[str, Any]],
        deterministic_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return status, per-failure decisions, rationale and review flag."""
        ...

class GroqVLMAdjudicator:
    """Vision adjudicator backed by Groq's OpenAI-compatible Chat Completions API.

    Requires GROQ_API_KEY. The default model is qwen/qwen3.8-27b, documented
    by Groq as accepting image inputs and JSON mode. Override with
    GROQ_VISION_MODEL if needed.
    """

    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 90,
        max_image_bytes: int = 20 * 1024 * 1024,
    ) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. Add it to your environment before running."
            )
        self.model = model or os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
        self.timeout = timeout
        self.max_image_bytes = max_image_bytes

    @staticmethod
    def _encode_image(image_path: str, max_bytes: int) -> str:
        path = Path(image_path)
        size = path.stat().st_size
        if size > max_bytes:
            raise ValueError(
                f"Image is {size / (1024 * 1024):.1f} MB; limit is "
                f"{max_bytes / (1024 * 1024):.0f} MB. Resize/compress it first."
            )
        mime_type, _ = mimetypes.guess_type(path.name)
        if mime_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise ValueError(f"Unsupported image type: {mime_type or path.suffix}")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    def adjudicate(
        self,
        image_path: str,
        predictions: Sequence[Dict[str, Any]],
        ground_truth: Sequence[Dict[str, Any]],
        deterministic_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ask Groq to adjudicate deterministic candidate failures.

        The VLM may confirm/reject a candidate or mark it uncertain. It cannot
        modify annotations or invent replacement bounding boxes.
        """
        image_data_url = self._encode_image(image_path, self.max_image_bytes)

        evidence = {
            "predictions": list(predictions),
            "ground_truth": list(ground_truth),
            "deterministic_analysis": deterministic_analysis,
        }
        system_prompt = (
            "You are a conservative visual quality-control judge for object "
            "detection. Inspect the supplied image and structured evidence. "
            "For each deterministic candidate failure, decide whether the "
            "failure is visually supported, contradicted, or uncertain. "
            "Ground truth is supplied as the annotation reference, but may "
            "itself be wrong: explicitly flag likely annotation errors. "
            "Do not invent objects, labels, boxes, or coordinates. Do not "
            "recalculate benchmark metrics. The image is authoritative for "
            "visual appearance; supplied coordinates are in pixel XYXY format. "
            "If visibility/occlusion/resolution makes a decision unreliable, "
            "choose uncertain. Return only valid JSON."
        )
        user_prompt = (
            "Adjudicate the candidate detections below against the image. "
            "For every item in deterministic_analysis.failures, return one "
            "decision with the same failure_index. Allowed decisions: "
            "'confirmed', 'rejected', 'uncertain'. Also return "
            "'annotation_issue' as true/false and a concise explanation. "
            "Overall status must be 'verified_failure' if at least one "
            "candidate is confirmed and no unresolved ambiguity dominates; "
            "'rejected' if all candidates are contradicted; otherwise "
            "'uncertain'. Schema: "
            "{\"status\":\"verified_failure|rejected|uncertain\","
            "\"requires_human_review\":true,"
            "\"decisions\":[{\"failure_index\":0,"
            "\"decision\":\"confirmed|rejected|uncertain\","
            "\"reason\":\"...\"}],"
            "\"annotation_issue\":false,\"reasoning\":\"...\"}.\n\n"
            "Evidence JSON:\n" + json.dumps(evidence, ensure_ascii=False)
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                },
            ],
            "temperature": 0.1,
            "max_completion_tokens": 1200,
            "response_format": {"type": "json_object"},
        }
        try:
            response = requests.post(
                self.API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            result = json.loads(content)
        except requests.HTTPError as exc:
            detail = ""
            try:
                detail = response.text[:1500]
            except Exception:
                pass
            raise RuntimeError(f"Groq API request failed: {exc}. {detail}") from exc
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Groq returned an invalid adjudication response: {exc}") from exc

        allowed_statuses = {"verified_failure", "rejected", "uncertain"}
        if result.get("status") not in allowed_statuses:
            raise ValueError(f"Groq returned invalid status: {result.get('status')!r}")
        if not isinstance(result.get("decisions"), list):
            raise ValueError("Groq response must contain a 'decisions' list.")

        valid_decisions = {"confirmed", "rejected", "uncertain"}
        expected_indices = set(range(len(deterministic_analysis.get("failures", []))))
        returned_indices = set()
        for decision in result["decisions"]:
            if not isinstance(decision, dict):
                raise ValueError("Each VLM decision must be a JSON object.")
            if decision.get("decision") not in valid_decisions:
                raise ValueError(f"Invalid per-failure decision: {decision.get('decision')!r}")
            index = decision.get("failure_index")
            if not isinstance(index, int) or index not in expected_indices:
                raise ValueError(f"Invalid failure_index: {index!r}")
            if index in returned_indices:
                raise ValueError(f"Duplicate failure_index: {index}")
            returned_indices.add(index)

        # Missing decisions are unresolved, never silently accepted.
        if returned_indices != expected_indices:
            result["status"] = "uncertain"
            result["requires_human_review"] = True
            result["reasoning"] = (
                str(result.get("reasoning", "")) +
                " Not all candidate failures received a decision."
            ).strip()

        if any(d["decision"] == "uncertain" for d in result["decisions"]):
            result["status"] = "uncertain"
            result["requires_human_review"] = True
        if result.get("annotation_issue"):
            result["status"] = "uncertain"
            result["requires_human_review"] = True

        result["model"] = self.model
        result["provider"] = "groq"
        return result


class VLMJudge:
    """Combine deterministic detection analysis with optional VLM review."""

    def __init__(
        self,
        adjudicator: Optional[VLMAdjudicator] = None,
        iou_threshold: float = 0.50,
        localization_iou_threshold: float = 0.10,
        duplicate_iou_threshold: float = 0.50,
    ) -> None:
        self.adjudicator = adjudicator
        self.thresholds = {
            "iou_threshold": iou_threshold,
            "localization_iou_threshold": localization_iou_threshold,
            "duplicate_iou_threshold": duplicate_iou_threshold,
        }

    def evaluate(
        self,
        image: str | Path,
        predictions: Sequence[Dict[str, Any]],
        ground_truth: Sequence[Dict[str, Any]],
        image_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        image_path = Path(image)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        analysis = match_detections(
            predictions=predictions,
            ground_truth=ground_truth,
            **self.thresholds,
        )

        base_result: Dict[str, Any] = {
            "image_id": image_id or image_path.stem,
            "image_path": str(image_path),
            "status": "candidate_failure" if analysis["is_failure"] else "no_failure_detected",
            "failure_types": sorted(analysis["failure_counts"]),
            "failure_counts": analysis["failure_counts"],
            "matches": analysis["matches"],
            "failures": analysis["failures"],
            "matching_config": analysis["matching_config"],
            "requires_human_review": False,
            "vlm_adjudication": None,
        }

        # Do not spend VLM calls on clean cases. A VLM can be configured to
        # review all cases later if the workflow requires visual auditing.
        if not analysis["is_failure"] or self.adjudicator is None:
            return base_result

        adjudication = self.adjudicator.adjudicate(
            image_path=str(image_path),
            predictions=predictions,
            ground_truth=ground_truth,
            deterministic_analysis=analysis,
        )
        allowed_statuses = {"verified_failure", "rejected", "uncertain"}
        status = adjudication.get("status")
        if status not in allowed_statuses:
            raise ValueError(
                "VLM adjudicator status must be one of: "
                + ", ".join(sorted(allowed_statuses))
            )

        base_result["status"] = status
        base_result["requires_human_review"] = (
            status == "uncertain" or bool(adjudication.get("requires_human_review", False))
        )
        base_result["vlm_adjudication"] = adjudication
        return base_result
