"""Optional image-analysis adapter for an OpenAI-compatible Cosmos Reasoner NIM.

No NVIDIA endpoint is hard-coded: deployments and catalog endpoints differ.
Set COSMOS_REASONER_ENDPOINT to the exact chat-completions URL supplied by
NVIDIA for the selected Reasoner deployment. This adapter is advisory only;
its output is not ground truth and must not directly label training examples.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import requests


class ReasonerError(RuntimeError):
    pass


class ReasonerNotConfigured(ReasonerError):
    pass


class CosmosReasonerClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str | None = None,
        model: str | None = None,
        timeout: tuple[int, int] = (20, 180),
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("COSMOS_REASONER_API_KEY") or os.getenv("NVIDIA_API_KEY")
        self.endpoint = endpoint or os.getenv("COSMOS_REASONER_ENDPOINT")
        self.model = model or os.getenv("COSMOS_REASONER_MODEL")
        self.timeout = timeout
        self.session = session or requests.Session()

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.endpoint and self.model)

    def analyze_image(
        self,
        image_path: str | Path,
        *,
        question: str = (
            "Describe the driving scene and identify visibility challenges. "
            "Pay particular attention to pedestrians, riders and motorcycles. "
            "Separate visible evidence from uncertainty. Do not invent objects."
        ),
        max_tokens: int = 700,
    ) -> dict[str, Any]:
        if not self.configured:
            raise ReasonerNotConfigured(
                "Set COSMOS_REASONER_API_KEY, COSMOS_REASONER_ENDPOINT and "
                "COSMOS_REASONER_MODEL using the exact deployed Reasoner API details."
            )
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        suffix = path.suffix.lower()
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        data_url = f"data:{mime};base64,{encoded}"
        payload = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        try:
            response = self.session.post(
                self.endpoint,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ReasonerError(f"Reasoner request failed: {exc}") from exc
        if not response.ok:
            raise ReasonerError(f"Reasoner HTTP {response.status_code}: {response.text[:1200]}")
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ReasonerError("Reasoner response did not match the expected chat-completions schema") from exc
        if isinstance(content, list):
            text_content = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        else:
            text_content = str(content)
        parsed = None
        cleaned = text_content.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        try:
            candidate = json.loads(cleaned.strip())
            if isinstance(candidate, dict):
                parsed = candidate
        except json.JSONDecodeError:
            pass
        return {
            "provider": "cosmos_reasoner",
            "model": self.model,
            "analysis_text": text_content,
            "analysis_json": parsed,
            "is_ground_truth": False,
            "requires_external_verification": True,
        }
