"""
Minimal integration test for CosmosClient interface and error handling.
"""

import unittest
import shutil
from pathlib import Path
from src.generation.cosmos_client import CosmosClient, CONDITION_PROMPT_TEMPLATES


class TestCosmosClient(unittest.TestCase):

    def setUp(self):
        self.client_mock = CosmosClient(mock_mode=True)
        # Create a tiny 1x1 test PNG image in outputs/
        self.test_img_dir = Path("outputs/test_fixtures")
        self.test_img_dir.mkdir(parents=True, exist_ok=True)
        self.test_img = self.test_img_dir / "sample_test.png"
        
        # 1x1 valid PNG bytes
        png_1x1 = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00"
            b"\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        self.test_img.write_bytes(png_1x1)

    def tearDown(self):
        if self.test_img_dir.exists():
            shutil.rmtree(self.test_img_dir, ignore_errors=True)

    def test_mock_generation(self):
        """Verify client functions in mock mode without API credentials."""
        res = self.client_mock.generate(
            image_path=str(self.test_img),
            condition="dense fog",
            output_dir="outputs/test_fixtures"
        )
        self.assertEqual(res["status"], "mock_success")
        self.assertTrue(res["mock"])
        self.assertIn("dense morning fog", res["prompt"])
        self.assertTrue(Path(res["metadata_file"]).exists())

    def test_missing_image_raises(self):
        """Verify client raises FileNotFoundError when source image does not exist."""
        with self.assertRaises(FileNotFoundError):
            self.client_mock.generate(
                image_path="non_existent_image.png",
                condition="fog"
            )

    def test_condition_templates(self):
        """Verify condition templates are populated."""
        self.assertIn("fog", CONDITION_PROMPT_TEMPLATES)
        self.assertIn("rain", CONDITION_PROMPT_TEMPLATES)
        self.assertIn("night glare", CONDITION_PROMPT_TEMPLATES)


if __name__ == "__main__":
    unittest.main()

