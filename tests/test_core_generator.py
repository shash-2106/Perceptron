import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.generation.core_generator import CampaignConfig, CoreGenerator


def _dataset(tmp_path: Path, image_count: int = 3) -> tuple[Path, list[Path]]:
    root = tmp_path / "dataset"
    split = root / "images" / "train"
    split.mkdir(parents=True)
    sources = []
    for index in range(image_count):
        source = split / f"frame_{index}.png"
        image = np.full((48, 64, 3), 70 + index * 30, dtype=np.uint8)
        assert cv2.imwrite(str(source), image)
        sources.append(source)
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
            }
        ),
        encoding="utf-8",
    )
    return config_path, sources


def _config(
    tmp_path: Path,
    dataset_config: Path,
    *,
    campaign_id: str = "test_campaign",
    transformations: list[str] | None = None,
    images_per_iteration: int = 1,
    max_iterations: int = 3,
    output_dir: Path | None = None,
) -> CampaignConfig:
    return CampaignConfig(
        campaign_id=campaign_id,
        dataset_config=dataset_config,
        transformations=transformations or ["fog"],
        images_per_iteration=images_per_iteration,
        max_iterations=max_iterations,
        seed=17,
        output_dir=output_dir or tmp_path / "artifacts",
    )


@pytest.mark.parametrize(
    "values, message",
    [
        ({"domain": "space"}, "domain"),
        ({"objective": "maximize"}, "objective"),
        ({"max_iterations": 0}, "max_iterations"),
        ({"images_per_iteration": 0}, "images_per_iteration"),
        ({"transformations": ["tornado"]}, "Unsupported"),
    ],
)
def test_campaign_config_rejects_invalid_values(tmp_path: Path, values: dict, message: str):
    dataset_config, _ = _dataset(tmp_path)
    with pytest.raises(ValueError, match=message):
        CampaignConfig(dataset_config=dataset_config, **values)


def test_campaign_config_defaults_and_normalises_supported_transforms(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path)
    config = CampaignConfig(dataset_config=dataset_config, transformations=["low light", "rain"])
    assert config.domain == "driving"
    assert config.objective == "improve_robustness"
    assert config.max_iterations == 10
    assert config.transformations == ["low_light", "rain"]

    pcb_config = CampaignConfig(domain="pcb", dataset_config=dataset_config)
    assert pcb_config.transformations == ["lighting_variations", "reflections", "blur"]


def test_invalid_dataset_split_and_output_inside_dataset_are_rejected(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path)
    config = _config(tmp_path, dataset_config, output_dir=tmp_path / "dataset")
    with pytest.raises(ValueError, match="must not be inside"):
        CoreGenerator(config)

    missing_split = CampaignConfig(
        dataset_config=dataset_config,
        dataset_split="test",
        output_dir=tmp_path / "other",
    )
    with pytest.raises(ValueError, match="has no valid split"):
        CoreGenerator(missing_split)


def test_real_generation_writes_output_metadata_and_preserves_source(tmp_path: Path):
    dataset_config, sources = _dataset(tmp_path, image_count=1)
    original = cv2.imread(str(sources[0]), cv2.IMREAD_COLOR).copy()
    generator = CoreGenerator(_config(tmp_path, dataset_config))

    result = generator.generate_iteration(1)

    assert result.successful_images == 1
    assert result.failures == 0
    assert result.source_images_selected == 1
    sample = result.generated_samples[0]
    output = Path(sample.generated_image)
    assert output.is_file()
    assert output.is_relative_to(generator.campaign_dir)
    assert sample.source_image == str(sources[0].resolve())
    assert sample.transformation == "fog"
    assert sample.transformation_parameters["severity"] == 0.5
    assert sample.status == "success"
    assert np.array_equal(cv2.imread(str(sources[0]), cv2.IMREAD_COLOR), original)

    saved_config = json.loads(generator.config_path.read_text(encoding="utf-8"))
    history = json.loads(generator.history_path.read_text(encoding="utf-8"))
    assert saved_config["campaign_id"] == result.campaign_id
    assert history["iterations"][0]["generated_samples"][0]["generated_image"] == str(output)


def test_multiple_transformations_and_iterations_create_unique_outputs(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path, image_count=4)
    generator = CoreGenerator(
        _config(
            tmp_path,
            dataset_config,
            transformations=["fog", "rain"],
            images_per_iteration=1,
        )
    )

    first = generator.generate_iteration(1)
    second = generator.generate_iteration(2)

    assert first.successful_images == second.successful_images == 2
    assert len({sample.generated_image for sample in first.generated_samples + second.generated_samples}) == 4
    assert {sample.transformation for sample in first.generated_samples} == {"fog", "rain"}
    assert all(Path(sample.generated_image).is_file() for sample in first.generated_samples + second.generated_samples)


def test_sampling_is_deterministic_for_same_seed_and_dataset(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path, image_count=5)
    left = CoreGenerator(
        _config(tmp_path, dataset_config, campaign_id="left", images_per_iteration=2)
    ).generate_iteration(1)
    right = CoreGenerator(
        _config(tmp_path, dataset_config, campaign_id="right", images_per_iteration=2)
    ).generate_iteration(1)

    assert [sample.source_image for sample in left.generated_samples] == [
        sample.source_image for sample in right.generated_samples
    ]
    assert [sample.seed for sample in left.generated_samples] == [
        sample.seed for sample in right.generated_samples
    ]


def test_seeded_transformation_parameters_are_reproducible(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path, image_count=1)
    first = CoreGenerator(_config(tmp_path, dataset_config, campaign_id="first")).generate_iteration(1)
    second = CoreGenerator(_config(tmp_path, dataset_config, campaign_id="second")).generate_iteration(1)
    assert first.generated_samples[0].transformation_parameters == second.generated_samples[0].transformation_parameters


def test_source_transformation_pairs_are_not_repeated_and_shortfall_is_reported(tmp_path: Path):
    dataset_config, sources = _dataset(tmp_path, image_count=2)
    generator = CoreGenerator(
        _config(tmp_path, dataset_config, images_per_iteration=2, max_iterations=3)
    )
    first = generator.generate_iteration(1)
    second = generator.generate_iteration(2)
    third = generator.generate_iteration(3)

    assert {sample.source_image for sample in first.generated_samples}.isdisjoint(
        {sample.source_image for sample in second.generated_samples}
    )
    assert third.successful_images == 0
    assert third.failures == 2
    assert all(error.status == "insufficient_sources" for error in third.errors)
    assert {sample.source_image for sample in first.generated_samples + second.generated_samples} == {
        str(path.resolve()) for path in sources
    }


def test_missing_source_and_engine_failure_are_recorded_without_success_samples(tmp_path: Path):
    dataset_config, sources = _dataset(tmp_path, image_count=1)
    generator = CoreGenerator(_config(tmp_path, dataset_config))
    sources[0].unlink()
    result = generator.generate_iteration(1)

    assert result.successful_images == 0
    assert result.failures == 1
    assert result.generated_samples == []
    assert "FileNotFoundError" in result.errors[0].reason


def test_corrupt_images_are_excluded_and_reported(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path, image_count=1)
    corrupt = tmp_path / "dataset" / "images" / "train" / "broken.jpg"
    corrupt.write_bytes(b"not an image")
    generator = CoreGenerator(_config(tmp_path, dataset_config))

    result = generator.generate_iteration(1)

    assert result.source_images_selected == 1
    assert result.successful_images == 1
    assert result.failures == 1
    assert result.errors[0].status == "invalid_source"
    assert result.errors[0].source_image == str(corrupt.resolve())


def test_transformation_engine_failure_is_recorded(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path, image_count=1)

    class BrokenEngine:
        def generate(self, **kwargs):
            raise RuntimeError("engine unavailable")

    generator = CoreGenerator(_config(tmp_path, dataset_config), engine=BrokenEngine())
    result = generator.generate_iteration(1)

    assert result.successful_images == 0
    assert result.failures == 1
    assert result.generated_samples == []
    assert result.errors[0].reason == "RuntimeError: engine unavailable"


def test_empty_dataset_is_handled_and_iteration_history_is_preserved(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path, image_count=0)
    config = _config(tmp_path, dataset_config, images_per_iteration=2, max_iterations=2)
    first_generator = CoreGenerator(config)
    first = first_generator.generate_iteration(1)
    second_generator = CoreGenerator(config)
    second = second_generator.generate_iteration(2)

    history = json.loads(first_generator.history_path.read_text(encoding="utf-8"))
    assert first.successful_images == second.successful_images == 0
    assert [entry["iteration"] for entry in history["iterations"]] == [1, 2]
    assert second_generator.completed_iterations == {1, 2}


def test_runtime_unsupported_transformation_is_rejected(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path, image_count=1)
    generator = CoreGenerator(_config(tmp_path, dataset_config))
    with pytest.raises(ValueError, match="Unsupported"):
        generator.generate_iteration(1, transformations=["sandstorm"])


def test_corrupt_existing_history_is_not_overwritten(tmp_path: Path):
    dataset_config, _ = _dataset(tmp_path, image_count=1)
    config = _config(tmp_path, dataset_config)
    generator = CoreGenerator(config)
    generator.history_path.write_text("{broken", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not read generation history"):
        CoreGenerator(config)
    assert generator.history_path.read_text(encoding="utf-8") == "{broken"
