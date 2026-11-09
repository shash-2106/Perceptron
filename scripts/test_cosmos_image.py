
import os
import base64
import requests

from pathlib import Path
from dotenv import load_dotenv
from PIL import Image
from io import BytesIO

load_dotenv()

API_KEY = os.getenv("COSMOS_API_KEY")
ENDPOINT = os.getenv(
    "COSMOS_ENDPOINT",
    "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano"
)

if not API_KEY:
    raise RuntimeError(
        "COSMOS_API_KEY missing. Check your .env file."
    )

prompt = """
Photorealistic forward-facing autonomous driving camera image
of an urban Indian road during dense morning fog.

Include:
- Clearly visible pedestrians.
- Motorcycle riders.
- Cars and realistic road infrastructure.
- Reduced visibility in the distance.
- Natural atmospheric fog.
- Realistic road perspective and lighting.

Create a single realistic image.
No text, labels, diagrams or bounding boxes.
"""

payload = {
    "model_mode": "text2image",
    "prompt": prompt,
    "resolution": "720_16_9",
    "seed": 42
}

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Accept": "application/json",
    "Content-Type": "application/json"
}

print("Connecting to NVIDIA Cosmos3 Nano...")
print("Generating image...")

try:
    response = requests.post(
        ENDPOINT,
        headers=headers,
        json=payload,
        timeout=600
    )

    if not response.ok:
        print("HTTP Status:", response.status_code)
        print("Error:", response.text[:2000])
        response.raise_for_status()

    result = response.json()

    if "b64_image" not in result:
        raise RuntimeError(
            f"Unexpected response fields: {list(result.keys())}"
        )

    image_bytes = base64.b64decode(
        result["b64_image"],
        validate=True
    )

    image = Image.open(BytesIO(image_bytes))
    image.verify()

    output_dir = Path("artifacts/cosmos_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "driving_fog.jpg"
    output_path.write_bytes(image_bytes)

    print("\nSUCCESS!")
    print("Image saved:", output_path.resolve())

except requests.exceptions.Timeout:
    print("Request timed out. Check whether the API request completed.")

except requests.exceptions.RequestException as error:
    print("API request failed:", str(error))
