from pathlib import Path
import cv2
import numpy as np

from src.generation.fallbacks import apply_transformation, infer_transformation
from src.generation.prompts import build_prompt, get_prompt_recipe
from src.generation.scenario_generator import generate_scenario
from src.generation.scenario_repository import ScenarioRepository


def test_domain_prompts():
    driving, negative = build_prompt("driving", "heavy fog on a highway with pedestrians")
    assert "dash-camera" in driving
    assert "bounding boxes" in negative
    pcb, _ = build_prompt("pcb", "missing-hole defect near a copper trace")
    assert "top-down" in pcb
    assert "mousebite" in get_prompt_recipe("pcb", "mousebite")
    assert "monsoon rain" in get_prompt_recipe("driving", "rain")


def test_transformation_inference():
    assert infer_transformation("dense fog in driving scene") == "fog"
    assert infer_transformation("night low-light road") == "low_light"
    assert infer_transformation("motion blur") == "motion_blur"


def test_all_opencv_transforms(tmp_path: Path):
    source = tmp_path / "source.jpg"
    image = np.full((128, 192, 3), 120, dtype=np.uint8)
    assert cv2.imwrite(str(source), image)
    for effect in ["fog", "rain", "low_light", "blur", "brightness", "contrast", "snow", "motion_blur"]:
        output = tmp_path / f"{effect}.jpg"
        apply_transformation(source, output, effect)
        assert output.exists()
        transformed = cv2.imread(str(output))
        assert transformed is not None and transformed.shape == image.shape


def test_common_generate_scenario_opencv(tmp_path: Path):
    source = tmp_path / "source.jpg"
    assert cv2.imwrite(str(source), np.full((100, 160, 3), 130, dtype=np.uint8))
    repository = ScenarioRepository(tmp_path / "repo")
    record = generate_scenario(
        prompt="heavy fog on a road",
        domain="driving",
        source_image_path=source,
        prefer_cosmos=False,
        repository=repository,
        seed=7,
    )
    assert record["generation_method"] == "opencv_transform"
    assert record["annotation_status"] == "unannotated"  # source image had no matching YOLO label
    assert Path(record["image_path"]).exists()
    assert repository.get(record["scenario_id"])["domain"] == "driving"
