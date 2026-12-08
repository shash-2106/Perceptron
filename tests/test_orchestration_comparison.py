
import json
from pathlib import Path

import cv2
import numpy as np

from tests.test_agent_orchestration import _adapters, _config
from src.agent.orchestration_comparison import (
    run_policy_orchestration_comparison,
)


def test_three_policy_arms_execute_under_matched_discovery_budget(
    tmp_path: Path,
):
    adapters, _, driving_yaml, driving_pt, _, _ = _adapters(tmp_path)

    # Four readable source images are required for this three-iteration
    # campaign because the generator avoids reusing source/transform pairs.
    image_dir = tmp_path / "driving_data" / "images" / "val"
    label_dir = tmp_path / "driving_data" / "labels" / "val"

    for index in (2, 3):
        image_path = image_dir / f"sample_{index}.png"

        assert cv2.imwrite(
            str(image_path),
            np.full((48, 64, 3), 80 + index * 30, dtype=np.uint8),
        )

        (label_dir / f"sample_{index}.txt").write_text(
            "0 0.5 0.5 0.25 0.25\n",
            encoding="utf-8",
        )

    config = _config(
        tmp_path,
        "driving",
        driving_yaml,
        driving_pt,
        campaign_id="matched-budget-test",
        transforms=["fog", "rain"],
        iterations=3,
    )

    output_path = tmp_path / "comparison.json"

    comparison = run_policy_orchestration_comparison(
        config,
        adapters,
        output_path=output_path,
    )

    assert comparison["status"] == "passed"

    validation = comparison["validation"]

    assert validation["all_arms_completed"] is True
    assert validation["eligible_pool_identical"] is True
    assert validation["actual_scenario_counts_equal"] is True
    assert validation["all_arms_consumed_requested_budget"] is True
    assert validation["matched_budget_passed"] is True

    assert set(comparison["arms"]) == {
        "fixed",
        "random",
        "adaptive",
    }

    assert comparison["requested_scenario_budget_per_arm"] == 4

    for policy_name, arm in comparison["arms"].items():
        assert arm["status"] == "completed"
        assert arm["seed"] == config.seed
        assert arm["budget"] == comparison["shared_budget"]
        assert arm["actual_scenario_count"] == 4

        manifest_path = Path(arm["selected_case_manifest"])
        assert manifest_path.is_file()

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        assert manifest["policy_name"] == policy_name
        assert manifest["manifest_type"] == "selected_stress_scenarios"
        assert len(manifest["cases"]) == 4

        for case in manifest["cases"]:
            assert case["source_image"]
            assert case["generated_image"]
            assert case["transformation"] in config.transformations

    assert output_path.is_file()

    saved_comparison = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert saved_comparison["status"] == "passed"
    assert len(saved_comparison["arms"]) == 3
