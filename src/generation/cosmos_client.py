"""Configurable NVIDIA Cosmos Generator client.

Set COSMOS_ENDPOINT to the exact inference URL shown by the selected NVIDIA
hosted model/API page, or to a self-hosted Cosmos Generator /v1/infer URL.
This deliberately does not invent a universal build.nvidia.com endpoint.
"""
from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any

import requests


class CosmosError(RuntimeError):
    pass


class CosmosNotConfigured(CosmosError):
    pass


class CosmosClient:
    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str | None = None,
        connect_timeout: int = 20,
        read_timeout: int = 900,
    ) -> None:
        self.api_key = api_key or os.getenv("COSMOS_API_KEY") or os.getenv("NVIDIA_API_KEY")
        self.endpoint = endpoint or os.getenv("COSMOS_ENDPOINT")
        self.timeout = (connect_timeout, read_timeout)
        self.session = requests.Session()

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.endpoint)

    def generate_image(
        self,
        prompt: str,
        output_path: str | Path,
        negative_prompt: str | None = None,
        seed: int | None = None,
        resolution: str = "720_1_1",
    ) -> dict[str, Any]:
        if not self.configured:
            raise CosmosNotConfigured(
                "Set COSMOS_API_KEY and COSMOS_ENDPOINT. Copy the exact endpoint "
                "from the NVIDIA model/API page; do not use the old placeholder URL."
            )

        payload: dict[str, Any] = {
            "model_mode": "text2image",
            "prompt": prompt,
            "resolution": resolution,
            "num_frames": 1,
        }
        if negative_prompt:
            payload["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["seed"] = int(seed)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        # Retry only explicit throttling responses. A timeout may mean the
        # server is still generating; retrying could create duplicate jobs.
        response = None
        for attempt in range(3):
            try:
                response = self.session.post(
                    self.endpoint, json=payload, headers=headers, timeout=self.timeout
                )
            except requests.RequestException as exc:
                raise CosmosError(f"Cosmos request failed: {exc}") from exc
            if response.status_code != 429:
                break
            if attempt == 2:
                break
            retry_after = response.headers.get("Retry-After")
            try:
                delay = min(60.0, max(1.0, float(retry_after))) if retry_after else 2 ** attempt
            except ValueError:
                delay = 2 ** attempt
            time.sleep(delay)

        assert response is not None
        if not response.ok:
            body = response.text[:1000]
            raise CosmosError(f"Cosmos HTTP {response.status_code}: {body}")

        try:
            result = response.json()
        except ValueError as exc:
            raise CosmosError("Cosmos response was not valid JSON") from exc

        # Cosmos Generator NIM T2I returns b64_image. Fail explicitly if the
        # chosen hosted endpoint uses a different response contract.
        image_b64 = result.get("b64_image")
        if not isinstance(image_b64, str) or not image_b64:
            raise CosmosError(
                "Response did not contain 'b64_image'. Confirm that the selected "
                "endpoint is a Cosmos text-to-image Generator endpoint and inspect its API schema."
            )
        if image_b64.startswith("data:"):
            image_b64 = image_b64.split(",", 1)[-1]
        try:
            image_bytes = base64.b64decode(image_b64, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise CosmosError("Cosmos returned invalid base64 image data") from exc

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(image_bytes)
        return {
            "provider": "nvidia_cosmos",
            "endpoint": self.endpoint,
            "seed": seed,
            "resolution": resolution,
            "response_keys": sorted(result.keys()),
        }
