from pathlib import Path

import cv2
import numpy as np
import yaml

from src.generation import scenario_generator as generator
from src.generation.scenario_generator import generate_scenario
from src.generation.scenario_repository import ScenarioRepository


def test_configured_train_split_uses_images_train(monkeypatch, tmp_path: Path):
    project = tmp_path
    (project / "configs").mkdir()
    dataset = project / "data" / "processed" / "idd_aw"
    images = dataset / "images" / "train"
    images.mkdir(parents=True)
    sample = images / "sample.png"
    cv2.imwrite(str(sample), np.full((20, 30, 3), 100, dtype=np.uint8))
    (project / "configs" / "domain2_idd.yaml").write_text(
        yaml.safe_dump({"path": "data/processed/idd_aw", "train": "images/train", "val": "images/val"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(generator, "_project_root", lambda: project)
    monkeypatch.setitem(generator.DOMAIN_CONFIGS, "driving", Path("configs/domain2_idd.yaml"))
    assert generator._find_source_image("driving", None, 1) == sample.resolve()


def test_candidate_annotation_is_copied_and_marked_review_required(tmp_path: Path):
    project = tmp_path
    source_image = project / "images" / "train" / "frame.png"
    source_label = project / "labels" / "train" / "frame.txt"
    source_image.parent.mkdir(parents=True)
    source_label.parent.mkdir(parents=True)
    cv2.imwrite(str(source_image), np.full((64, 96, 3), 120, dtype=np.uint8))
    source_label.write_text("3 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    repository = ScenarioRepository(project / "scenario_repo")
    record = generate_scenario(
        prompt="dense fog", domain="driving", source_image_path=source_image,
        transformation="fog", prefer_cosmos=False, seed=11, repository=repository,
    )
    candidate = Path(record["candidate_annotation_path"])
    assert candidate.is_file()
    assert candidate.read_text(encoding="utf-8") == source_label.read_text(encoding="utf-8")
    assert record["annotation_status"] == "inherited_needs_review"
    assert record["candidate_annotation_review_required"] is True
    assert record["ground_truth_annotation_path"] is None


def test_seed_reproduces_stochastic_transform(tmp_path: Path):
    source = tmp_path / "source.png"
    cv2.imwrite(str(source), np.full((100, 120, 3), 90, dtype=np.uint8))
    from src.generation.fallbacks import apply_transformation
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    apply_transformation(source, first, "rain", seed=123)
    apply_transformation(source, second, "rain", seed=123)
    a, b = cv2.imread(str(first)), cv2.imread(str(second))
    assert np.array_equal(a, b)
