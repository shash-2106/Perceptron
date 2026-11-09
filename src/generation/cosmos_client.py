"""
Configurable NVIDIA Cosmos Client for Physical AI World Generation & Scenario Testing.

Supports:
- Text-to-image generation via hosted Cosmos endpoints
- Image-to-video conditioning and frame extraction for driving and PCB domains
- Seamless integration with BaseScenarioGenerator and UnifiedScenarioManager
- Deterministic mock / dry-run mode for local unit testing without credentials
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import struct
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from src.generation.base import BaseScenarioGenerator

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class CosmosError(RuntimeError):
    """Base error for Cosmos operations."""
    pass


class CosmosNotConfigured(CosmosError):
    """Raised when Cosmos credentials or endpoints are missing."""
    pass


CONDITION_PROMPT_TEMPLATES: Dict[str, str] = {
    # Domain 2: Autonomous Driving
    "fog": (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene under dense morning fog. "
        "Preserve the original road layout, vehicles, buildings, traffic signs, and camera perspective as closely as possible. "
        "Introduce atmospheric scattering, reduced contrast, and limited visibility. "
        "Maintain physically plausible lighting and realistic environmental conditions."
    ),
    "dense fog": (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene under dense morning fog. "
        "Preserve the original road layout, vehicles, buildings, traffic signs, and camera perspective as closely as possible. "
        "Introduce atmospheric scattering, reduced contrast, and limited visibility."
    ),
    "rain": (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene during heavy monsoon rain. "
        "Preserve the original road geometry, vehicles, and surroundings while introducing raindrops on windshield, "
        "wet road surface reflections, heavy water spray from vehicle tires, and diffused headlight glare."
    ),
    "heavy monsoon rain": (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene during heavy monsoon rain. "
        "Preserve the original road geometry, vehicles, and surroundings while introducing raindrops on windshield, "
        "wet road surface reflections, heavy water spray from vehicle tires, and diffused headlight glare."
    ),
    "night glare": (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene at night under low illumination. "
        "Preserve vehicles and road layout while adding strong oncoming headlight glare, harsh streetlamp halos, "
        "deep shadow contrast, and reduced dynamic range typical of automotive sensors."
    ),
    "glare": (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene at night under low illumination. "
        "Preserve vehicles and road layout while adding strong oncoming headlight glare, harsh streetlamp halos, "
        "deep shadow contrast, and reduced dynamic range typical of automotive sensors."
    ),
    "low light": (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene under low illumination and twilight. "
        "Preserve road structure and vehicle silhouettes while increasing sensor shot noise and shadow depth."
    ),
    "low_lighting": (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene under low illumination and twilight. "
        "Preserve road structure and vehicle silhouettes while increasing sensor shot noise and shadow depth."
    ),
    "occlusion": (
        "Generate realistic dashcam footage with lens contamination, rain droplet smudges, and wiper residue occluding partial camera field of view."
    ),

    # Domain 1: PCB Defect Inspection
    "lighting variations": (
        "Generate microscopic industrial optical inspection footage of this printed circuit board under non-uniform illumination. "
        "Introduce directional shadow falloff and uneven ring-light brightness while preserving trace geometry and defect regions."
    ),
    "lighting_variation": (
        "Generate microscopic industrial optical inspection footage of this printed circuit board under non-uniform illumination. "
        "Introduce directional shadow falloff and uneven ring-light brightness while preserving trace geometry and defect regions."
    ),
    "reflections": (
        "Generate microscopic industrial inspection footage of this PCB with specular reflections and glints off metallic copper traces and solder pads."
    ),
    "blur": (
        "Generate microscopic inspection footage of this PCB undergoing optical defocus blur and high-speed conveyor belt vibration blur."
    ),
    "pcb_occlusion": (
        "Generate microscopic inspection footage of this PCB with synthetic airborne particulate contamination, dust flecks, and solder flux residue."
    ),
}


def _load_env_dict(env_path: Path = Path(".env")) -> Dict[str, str]:
    """Parse .env variables safely without external dependencies."""
    env_vars: Dict[str, str] = {}
    if not env_path.exists():
        return env_vars
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            env_vars[k.strip()] = v.strip().strip("'\"")
    return env_vars


def _inspect_image(image_path: Path):
    """Inspect image header to detect MIME type and dimensions."""
    with open(image_path, "rb") as f:
        head = f.read(32)
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            w, h = struct.unpack(">II", head[16:24])
            return w, h, "image/png"
        elif head.startswith(b"\xff\xd8"):
            f.seek(0)
            data = f.read()
            idx = 2
            size = len(data)
            while idx < size:
                marker, length = struct.unpack(">2H", data[idx:idx + 4])
                idx += 2
                if 0xffc0 <= marker <= 0xffc3:
                    h, w = struct.unpack(">HH", data[idx + 1:idx + 5])
                    return w, h, "image/jpeg"
                idx += length
            return None, None, "image/jpeg"
    return None, None, "application/octet-stream"


class CosmosClient(BaseScenarioGenerator):
    """
    Client for NVIDIA Cosmos Hosted or Self-Hosted NIM Inference API.
    Implements BaseScenarioGenerator for seamless modular switching.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        mock_mode: Optional[bool] = None,
        timeout: int = 120,
        connect_timeout: int = 20,
        read_timeout: int = 900,
    ) -> None:
        env_vars = _load_env_dict()
        self.api_key = (
            api_key
            or os.getenv("COSMOS_API_KEY")
            or os.getenv("NVIDIA_API_KEY")
            or env_vars.get("COSMOS_API_KEY")
            or env_vars.get("NVIDIA_API_KEY")
        )
        self.endpoint = (
            endpoint
            or os.getenv("COSMOS_ENDPOINT")
            or env_vars.get("COSMOS_ENDPOINT")
        )
        self.timeout = (connect_timeout, read_timeout)
        self.single_timeout = timeout
        self.session = requests.Session()

        # Mock mode if explicitly requested or if keys are missing/placeholder
        if mock_mode is not None:
            self.mock_mode = mock_mode
        else:
            is_placeholder = not self.api_key or self.api_key in (
                "your_api_key_here",
                "your_nvidia_api_key",
                "your_nvidia_api_key_here",
            )
            self.mock_mode = is_placeholder

    @property
    def configured(self) -> bool:
        """True if non-placeholder credentials, endpoint, and COSMOS_ENABLED are present."""
        cosmos_enabled = os.getenv("COSMOS_ENABLED", "false").lower() in ("true", "1", "yes")
        return bool(cosmos_enabled and self.api_key and self.endpoint and not self.mock_mode)

    def generate_image(
        self,
        prompt: str,
        output_path: str | Path,
        negative_prompt: str | None = None,
        seed: int | None = None,
        resolution: str = "720_1_1",
    ) -> dict[str, Any]:
        """Upstream text2image generator used by scenario_generator.py."""
        if not self.configured:
            raise CosmosNotConfigured(
                "Set COSMOS_API_KEY and COSMOS_ENDPOINT. Copy the exact endpoint "
                "from the NVIDIA model/API page; do not use the placeholder URL."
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

        image_b64 = result.get("b64_image")
        if not isinstance(image_b64, str) or not image_b64:
            raise CosmosError("Response did not contain 'b64_image'. Confirm endpoint schema.")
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

    def generate(
        self,
        image_path: str,
        condition: str = "fog",
        domain: str = "driving",
        output_dir: Optional[str] = None,
        severity: float = 0.5,
        prompt: Optional[str] = None,
        seed: int = 42,
        height: int = 720,
        width: int = 1280,
        frames_count: int = 121,
        fps: int = 24,
        raise_on_error: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate synthetic scenario video/frame via image conditioning."""
        img_p = Path(image_path)
        if not img_p.exists():
            raise FileNotFoundError(f"Source conditioning image not found: {image_path}")

        out_dir_p = Path(output_dir or "outputs/cosmos") / domain / condition.lower().replace(" ", "_")
        out_dir_p.mkdir(parents=True, exist_ok=True)

        w, h, mime_type = _inspect_image(img_p)
        effective_prompt = prompt or CONDITION_PROMPT_TEMPLATES.get(
            condition.lower(),
            f"Generate realistic physical observation footage under adverse {condition} conditions while preserving scene layout."
        )

        condition_tag = condition.lower().replace(" ", "_")
        video_out_path = out_dir_p / f"{img_p.stem}_{condition_tag}.mp4"
        frame_out_path = out_dir_p / f"{img_p.stem}_{condition_tag}_frame.png"
        meta_out_path = out_dir_p / f"{img_p.stem}_{condition_tag}_meta.json"

        # Mock Mode
        if self.mock_mode:
            mock_result = {
                "status": "mock_success",
                "backend": "cosmos_api",
                "domain": domain,
                "condition": condition,
                "source_image": str(img_p),
                "output_image": str(frame_out_path),
                "output_video": str(video_out_path),
                "prompt": effective_prompt,
                "seed": seed,
                "mock": True,
                "timestamp": datetime.now().isoformat(),
                "duration_sec": 0.05,
                "annotation_status": "mock_unannotated",
                "annotation_note": "Mock mode: synthetic output copied directly from source image for local verification.",
                "metadata_file": str(meta_out_path),
            }
            shutil.copyfile(img_p, frame_out_path)
            meta_out_path.write_text(json.dumps(mock_result, indent=2))
            return mock_result

        # Live Execution
        start_time = datetime.now()
        with open(img_p, "rb") as f:
            b64_img = base64.b64encode(f.read()).decode("utf-8")
        data_uri = f"data:{mime_type};base64,{b64_img}"

        payload = {
            "prompt": effective_prompt,
            "image": data_uri,
            "height": height,
            "width": width,
            "num_frames": frames_count,
            "fps": fps,
            "seed": seed,
        }

        req = urllib.request.Request(
            url=self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "Perceptron-CosmosClient/2.0",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.single_timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))

            if "b64_video" in resp_data and resp_data["b64_video"]:
                video_bytes = base64.b64decode(resp_data["b64_video"])
                video_out_path.write_bytes(video_bytes)
                frame_extracted = self._extract_frame(video_out_path, frame_out_path)

                result_meta = {
                    "status": "success",
                    "backend": "cosmos_api",
                    "domain": domain,
                    "condition": condition,
                    "source_image": str(img_p),
                    "output_image": str(frame_out_path) if frame_extracted else None,
                    "output_video": str(video_out_path),
                    "timestamp": datetime.now().isoformat(),
                    "duration_sec": (datetime.now() - start_time).total_seconds(),
                    "model": "nvidia/cosmos3-nano",
                    "prompt": effective_prompt,
                    "seed": seed,
                    "mock": False,
                    "annotation_status": "geometry_perturbed",
                    "annotation_note": "Generative transformation may alter object geometry.",
                    "metadata": {"endpoint": self.endpoint},
                }
                meta_out_path.write_text(json.dumps(result_meta, indent=2))
                return result_meta
            else:
                raise ValueError(f"Cosmos API response missing 'b64_video': {list(resp_data.keys())}")

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            failure_meta = {
                "status": "error",
                "backend": "cosmos_api",
                "domain": domain,
                "condition": condition,
                "source_image": str(img_p),
                "output_image": None,
                "output_video": None,
                "http_status": e.code,
                "http_reason": e.reason,
                "error_details": err_body.strip(),
                "endpoint": self.endpoint,
                "timestamp": datetime.now().isoformat(),
                "annotation_status": "failed",
                "annotation_note": f"Cosmos API request failed with HTTP {e.code} ({e.reason}).",
            }
            meta_out_path.write_text(json.dumps(failure_meta, indent=2))
            if raise_on_error:
                raise RuntimeError(f"Cosmos API HTTP {e.code} Error: {err_body.strip()}") from e
            return failure_meta

        except Exception as e:
            failure_meta = {
                "status": "error",
                "backend": "cosmos_api",
                "domain": domain,
                "condition": condition,
                "source_image": str(img_p),
                "output_image": None,
                "output_video": None,
                "error_type": type(e).__name__,
                "error_details": str(e),
                "endpoint": self.endpoint,
                "timestamp": datetime.now().isoformat(),
                "annotation_status": "failed",
                "annotation_note": f"Cosmos API connection error: {e}",
            }
            meta_out_path.write_text(json.dumps(failure_meta, indent=2))
            if raise_on_error:
                raise
            return failure_meta

    def _extract_frame(self, video_path: Path, output_frame_path: Path) -> bool:
        """Extract first frame from generated video."""
        if HAS_CV2:
            cap = cv2.VideoCapture(str(video_path))
            ret, frame = cap.read()
            if ret and frame is not None:
                cv2.imwrite(str(output_frame_path), frame)
                cap.release()
                return True
            cap.release()

        ret = os.system(f"ffmpeg -y -i '{video_path}' -vframes 1 -q:v 2 '{output_frame_path}' >/dev/null 2>&1")
        return ret == 0 and output_frame_path.exists()