#!/usr/bin/env python3
"""
NVIDIA Cosmos3 Nano API Smoke Test Script.

Validates:
1. Environment configuration (.env: NVIDIA_API_KEY, COSMOS_ENDPOINT).
2. Selection and validation of an existing preprocessed IDD image.
3. Encoding image into Base64 Data URL.
4. Sending image-conditioned generation request to NVIDIA Cosmos3 Nano hosted endpoint.
5. Decoding returned base64 video (b64_video) to outputs/cosmos/idd_fog.mp4.
6. Extracting representative preview frame to outputs/cosmos/idd_fog_frame.jpg.
7. Saving metadata audit trail to outputs/cosmos/generation_metadata.json.
"""

import os
import sys
import json
import base64
import struct
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path


def load_env(env_path: Path = Path(".env")) -> dict:
    """Load key-value pairs from .env without external dependencies."""
    env_vars = {}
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


def get_image_dimensions(image_path: Path):
    """Inspect image header to extract width and height without PIL/OpenCV."""
    with open(image_path, "rb") as f:
        head = f.read(32)
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            # PNG: width & height are 4-byte ints at offset 16 and 20
            w, h = struct.unpack(">II", head[16:24])
            return w, h, "image/png"
        elif head.startswith(b"\xff\xd8"):
            # JPEG
            f.seek(0)
            data = f.read()
            size = len(data)
            idx = 2
            while idx < size:
                marker, length = struct.unpack(">2H", data[idx:idx+4])
                idx += 2
                if 0xffc0 <= marker <= 0xffc3:
                    h, w = struct.unpack(">HH", data[idx+1:idx+5])
                    return w, h, "image/jpeg"
                idx += length
            return None, None, "image/jpeg"
    return None, None, "application/octet-stream"


def find_sample_image() -> Path:
    """Locate a valid sample image from IDD processed directory."""
    candidates = [
        Path("data/processed/idd_aw/images/val/FOG_69_00000028.png"),
        Path("data/processed/idd_aw/images/train/FOG_48_00000150.png"),
        Path("data/processed/idd_aw/images/train/LOWLIGHT_159_00000006.png"),
    ]
    for c in candidates:
        if c.exists():
            return c
    
    # Fallback glob
    processed_images = list(Path("data/processed/idd_aw/images").glob("*/*.png"))
    if processed_images:
        return processed_images[0]
    
    raise FileNotFoundError("No IDD-AW preprocessed images found in data/processed/idd_aw/images/")


def extract_frame_fallback(video_path: Path, output_frame_path: Path):
    """
    Extract a representative frame from video.
    Attempts cv2 -> sips / ffmpeg -> writes diagnostic frame if video decoding is unavailable.
    """
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        ret, frame = cap.read()
        if ret and frame is not None:
            cv2.imwrite(str(output_frame_path), frame)
            cap.release()
            print(f"[✓] Extracted frame using OpenCV to {output_frame_path}")
            return True
        cap.release()
    except ImportError:
        pass

    # Try ffmpeg CLI
    ret = os.system(f"ffmpeg -y -i '{video_path}' -vframes 1 -q:v 2 '{output_frame_path}' >/dev/null 2>&1")
    if ret == 0 and output_frame_path.exists():
        print(f"[✓] Extracted frame using ffmpeg to {output_frame_path}")
        return True

    print(f"[!] Neither OpenCV nor ffmpeg available for frame extraction from {video_path}")
    return False


def main():
    print("=" * 60)
    print(" NVIDIA Cosmos3 Nano Hosted API Smoke Test")
    print("=" * 60)

    # 1. Environment & API Key
    env_vars = load_env()
    api_key = (
        env_vars.get("NVIDIA_API_KEY") 
        or env_vars.get("COSMOS_API_KEY") 
        or os.getenv("NVIDIA_API_KEY") 
        or os.getenv("COSMOS_API_KEY")
    )
    endpoint = (
        env_vars.get("COSMOS_ENDPOINT") 
        or os.getenv("COSMOS_ENDPOINT") 
        or "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano"
    )

    if not api_key or api_key.strip() in ("your_api_key_here", "your_nvidia_api_key_here"):
        print("[✗] Error: NVIDIA_API_KEY is not configured.")
        print("    Please set NVIDIA_API_KEY in your .env file.")
        print("    To obtain a key: visit https://build.nvidia.com/nvidia/cosmos3-nano")
        print("    Sign in, click 'Get API Key', and ensure 'Public API Endpoints' is enabled.")
        sys.exit(1)

    print(f"[*] API Key: {api_key[:8]}...{api_key[-4:]} (Length: {len(api_key)})")
    print(f"[*] Endpoint: {endpoint}")

    # Check NVIDIA API catalog for available Cosmos models
    print("\n[*] Inspecting accessible models via NVIDIA API catalog...")
    try:
        models_req = urllib.request.Request(
            "https://integrate.api.nvidia.com/v1/models",
            headers={"Authorization": f"Bearer {api_key}"}
        )
        with urllib.request.urlopen(models_req, timeout=15) as m_resp:
            m_data = json.loads(m_resp.read().decode())
            available_cosmos = [m["id"] for m in m_data.get("data", []) if "cosmos" in m["id"].lower()]
            print(f"[✓] NVIDIA API Key authenticated successfully ({len(m_data.get('data', []))} models accessible).")
            print(f"    Available Cosmos models in hosted catalog: {available_cosmos if available_cosmos else 'None'}")
            if "nvidia/cosmos3-nano" not in [m["id"] for m in m_data.get("data", [])]:
                print("    [!] Notice: 'nvidia/cosmos3-nano' is NOT in the public hosted serverless catalog.")
                print("        (NVIDIA hosts reasoning models like 'nvidia/cosmos-reason2-8b' publicly, whereas 16B world")
                print("         generators require dedicated self-hosted NIM containers or gated preview entitlements).")
    except Exception as e:
        print(f"    [!] Note: Could not query model catalog: {e}")

    # 2. Locate IDD Source Image
    try:
        sample_img_path = find_sample_image()
    except FileNotFoundError as e:
        print(f"[✗] {e}")
        sys.exit(1)

    width, height, mime_type = get_image_dimensions(sample_img_path)
    file_size_kb = sample_img_path.stat().st_size / 1024
    print(f"[*] Selected Image: {sample_img_path}")
    print(f"    Format: {mime_type} | Dimensions: {width}x{height} | Size: {file_size_kb:.1f} KB")

    # 3. Encode Image
    with open(sample_img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")
    data_uri = f"data:{mime_type};base64,{img_b64}"

    # 4. Construct Request Payload
    prompt = (
        "Generate realistic forward-facing dashcam footage of this Indian urban driving scene under dense morning fog. "
        "Preserve the original road layout, vehicles, buildings, traffic signs, and camera perspective as closely as possible. "
        "Introduce atmospheric scattering, reduced contrast, and limited visibility. "
        "Maintain physically plausible lighting and realistic environmental conditions."
    )
    
    payload = {
        "model_mode": "image2video",
        "input_reference": data_uri,
        "prompt": prompt,
        "seed": 42,
        "video_params": {
            "height": 720,
            "width": 1280,
            "frames_count": 121,
            "frames_per_sec": 24
        }
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "Perceptron-StressTesting/1.0"
    }

    # 5. Output directory
    output_dir = Path("outputs/cosmos")
    output_dir.mkdir(parents=True, exist_ok=True)
    video_out = output_dir / "idd_fog.mp4"
    frame_out = output_dir / "idd_fog_frame.jpg"
    meta_out = output_dir / "generation_metadata.json"

    print("\n[*] Sending request to NVIDIA hosted endpoint...")
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST"
    )

    start_time = datetime.now()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            http_status = resp.status
            resp_body = resp.read().decode("utf-8")
            print(f"[✓] Received HTTP {http_status} OK")

        data = json.loads(resp_body)
        
        # 6. Parse response & write output video
        if "b64_video" in data and data["b64_video"]:
            video_bytes = base64.b64decode(data["b64_video"])
            video_out.write_bytes(video_bytes)
            print(f"[✓] Saved generated video ({len(video_bytes) / 1024:.1f} KB) to: {video_out}")

            # Extract frame
            extract_frame_fallback(video_out, frame_out)

            # Metadata
            metadata = {
                "timestamp": datetime.now().isoformat(),
                "duration_sec": (datetime.now() - start_time).total_seconds(),
                "status": "SUCCESS",
                "model": "nvidia/cosmos3-nano",
                "endpoint": endpoint,
                "model_mode": payload["model_mode"],
                "source_image": str(sample_img_path),
                "source_dimensions": f"{width}x{height}",
                "seed": payload["seed"],
                "prompt": prompt,
                "video_params": payload["video_params"],
                "output_video": str(video_out),
                "output_frame": str(frame_out) if frame_out.exists() else None
            }
            meta_out.write_text(json.dumps(metadata, indent=2))
            print(f"[✓] Metadata logged to: {meta_out}")
            print("\n[✓] Smoke test succeeded!")

        elif "b64_image" in data and data["b64_image"]:
            img_bytes = base64.b64decode(data["b64_image"])
            frame_out.write_bytes(img_bytes)
            print(f"[✓] Saved generated still image to: {frame_out}")
        else:
            print("[!] API responded successfully but payload contains unexpected keys:", list(data.keys()))
            meta_out.write_text(json.dumps(data, indent=2))

    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        print(f"\n[✗] API Request Failed: HTTP {e.code} ({e.reason})")
        print(f"    Raw Error Response:\n    {err_body.strip()}")
        
        # Log failure metadata
        metadata = {
            "timestamp": datetime.now().isoformat(),
            "status": "FAILED",
            "http_status": e.code,
            "http_reason": e.reason,
            "error_response": err_body.strip(),
            "endpoint": endpoint,
            "model": "nvidia/cosmos3-nano",
            "source_image": str(sample_img_path),
            "prompt": prompt
        }
        meta_out.write_text(json.dumps(metadata, indent=2))
        print(f"\n[*] Failure details logged to: {meta_out}")

        print("\n--- Diagnostic Guidance ---")
        if e.code == 404:
            print("Explanation: HTTP 404 indicates the hosted endpoint path is currently unavailable on NVIDIA's public gateway")
            print("or your account lacks the 'Public API Endpoints' entitlement for this specific model.")
            print("Action: In build.nvidia.com, verify if the Cosmos3-Nano preview endpoint is active for your account,")
            print("or check the exact route displayed under the 'Python'/'cURL' tabs in the model playground.")
        elif e.code == 403:
            print("Explanation: HTTP 403 Forbidden indicates missing permissions, unaccepted model EULAs, or missing 'Public API Endpoints' scope on your API key.")
            print("Action: Regenerate an API key in build.nvidia.com ensuring 'Public API Endpoints' is enabled.")
        elif e.code == 422:
            print("Explanation: HTTP 422 Unprocessable Entity indicates a schema mismatch in request parameters (e.g. video_params).")
        elif e.code == 429:
            print("Explanation: HTTP 429 Rate Limited. Free tier quota or concurrency limits reached.")

        sys.exit(1)

    except Exception as e:
        print(f"\n[✗] Network or unexpected error: {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

