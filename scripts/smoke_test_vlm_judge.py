"""Live Groq VLM Judge smoke test; does not require any downloaded dataset.

Run from repository root:
    python scripts/smoke_test_vlm_judge.py
"""
import json
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.perception.judge import GroqVLMAdjudicator, VLMJudge


def main():
    # Synthetic scene: a simple, clearly visible red rectangle is annotated
    # as an object, while YOLO is deliberately given no prediction (FN).
    with tempfile.TemporaryDirectory() as tmp:
        image_path = Path(tmp) / "synthetic_case.png"
        image = Image.new("RGB", (640, 480), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((180, 120, 360, 340), fill="red", outline="black", width=4)
        image.save(image_path)

        ground_truth = [{
            "class_id": 0,
            "class_name": "synthetic_object",
            "bbox_xyxy": [180, 120, 360, 340],
        }]
        predictions = []

        judge = VLMJudge(adjudicator=GroqVLMAdjudicator())
        result = judge.evaluate(
            image=image_path,
            predictions=predictions,
            ground_truth=ground_truth,
            image_id="groq_smoke_test_fn",
        )
        print(json.dumps(result, indent=2))
        print("\nSmoke test status:", result["status"])
        print("Note: this synthetic shape tests API wiring, not real-world "
              "object recognition quality.")


if __name__ == "__main__":
    main()
