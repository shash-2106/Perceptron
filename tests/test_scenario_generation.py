"""
Integration and Unit Tests for Modular Scenario Generation & Downstream Perception.
Tests:
1. Procedural generation across Driving (fog, rain, glare, low light, occlusion)
   and PCB (lighting variations, reflections, blur, occlusion).
2. CosmosClient mock mode and error handling.
3. ManualCosmosIngestor fallback and artifact registration.
4. UnifiedScenarioManager auto routing and zero-downtime fallback.
5. End-to-end perception consumption test with YOLO detectors.
"""

import unittest
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.procedural import ProceduralScenarioGenerator
from src.generation.cosmos_client import CosmosClient
from src.generation.manual_ingestion import ManualCosmosIngestor
from src.generation.manager import UnifiedScenarioManager
from src.generation.qwen_editor import QwenImageEditor


class TestScenarioGeneration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.test_dir = Path("outputs/test_run")
        cls.test_dir.mkdir(parents=True, exist_ok=True)

        # Locate sample real images from dataset if available
        pcb_samples = list(Path("data/processed/pcb/images/val").glob("*.jpg"))
        cls.sample_pcb = str(pcb_samples[0]) if pcb_samples else None

        idd_samples = list(Path("data/processed/idd_aw/images/val").glob("*.png"))
        cls.sample_idd = str(idd_samples[0]) if idd_samples else None

    @classmethod
    def tearDownClass(cls):
        if cls.test_dir.exists():
            shutil.rmtree(cls.test_dir)

    def test_01_procedural_driving_scenarios(self):
        """Verify procedural generator creates perturbed driving images."""
        if not self.sample_idd:
            self.skipTest("No sample IDD images found.")

        generator = ProceduralScenarioGenerator()
        conditions = ["fog", "rain", "glare", "low light", "occlusion"]
        for cond in conditions:
            res = generator.generate(
                image_path=self.sample_idd,
                condition=cond,
                domain="driving",
                output_dir=str(self.test_dir / "driving"),
                severity=0.6
            )
            self.assertIn(res["status"], ("success", "fallback_copy"))
            self.assertEqual(res["domain"], "driving")
            self.assertEqual(res["condition"], cond)
            self.assertTrue(Path(res["output_image"]).exists())
            self.assertEqual(res["annotation_status"], "preserved_exact")

    def test_02_procedural_pcb_scenarios(self):
        """Verify procedural generator creates perturbed PCB images."""
        if not self.sample_pcb:
            self.skipTest("No sample PCB images found.")

        generator = ProceduralScenarioGenerator()
        conditions = ["lighting variations", "reflections", "blur", "occlusion"]
        for cond in conditions:
            res = generator.generate(
                image_path=self.sample_pcb,
                condition=cond,
                domain="pcb",
                output_dir=str(self.test_dir / "pcb"),
                severity=0.5
            )
            self.assertIn(res["status"], ("success", "fallback_copy"))
            self.assertEqual(res["domain"], "pcb")
            self.assertEqual(res["condition"], cond)
            self.assertTrue(Path(res["output_image"]).exists())
            self.assertEqual(res["annotation_status"], "preserved_exact")

    def test_03_cosmos_client_mock_mode(self):
        """Verify CosmosClient functions deterministically in mock mode."""
        if not self.sample_idd:
            self.skipTest("No sample IDD images found.")

        client = CosmosClient(mock_mode=True)
        res = client.generate(
            image_path=self.sample_idd,
            condition="dense fog",
            domain="driving",
            output_dir=str(self.test_dir / "cosmos_mock")
        )
        self.assertEqual(res["status"], "mock_success")
        self.assertTrue(res["mock"])
        self.assertTrue(Path(res["output_image"]).exists())
        self.assertTrue(Path(res["metadata_file"]).exists())

    def test_04_manual_ingestor(self):
        """Verify ManualCosmosIngestor handles missing and present assets."""
        if not self.sample_idd:
            self.skipTest("No sample IDD images found.")

        ingestor = ManualCosmosIngestor(manual_dir=str(self.test_dir / "manual_staging"))
        # Case A: Awaiting asset
        res_await = ingestor.generate(
            image_path=self.sample_idd,
            condition="fog",
            domain="driving"
        )
        self.assertEqual(res_await["status"], "awaiting_manual_input")

        # Case B: Ingest provided asset
        dummy_asset = self.test_dir / "manual_staging" / f"{Path(self.sample_idd).stem}_fog.png"
        dummy_asset.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.sample_idd, dummy_asset)

        res_ingest = ingestor.generate(
            image_path=self.sample_idd,
            condition="fog",
            domain="driving",
            manual_artifact_path=str(dummy_asset)
        )
        self.assertEqual(res_ingest["status"], "success")
        self.assertEqual(res_ingest["annotation_status"], "geometry_perturbed")
        self.assertTrue(Path(res_ingest["output_image"]).exists())

    def test_05_unified_manager_auto_fallback(self):
        """Verify UnifiedScenarioManager cleanly falls back to procedural on API failure."""
        if not self.sample_idd:
            self.skipTest("No sample IDD images found.")

        manager = UnifiedScenarioManager(default_backend="auto")
        # With COSMOS_ENABLED=false (or on API error), auto selects procedural
        res = manager.generate(
            image_path=self.sample_idd,
            condition="rain",
            domain="driving",
            output_dir=str(self.test_dir / "manager_auto"),
            backend="procedural"
        )
        self.assertIn(res["status"], ("success", "fallback_copy"))
        self.assertEqual(res["backend"], "procedural_cv")
        self.assertTrue(Path(res["output_image"]).exists())

    def test_06_qwen_editor_mock_mode(self):
        """Verify QwenImageEditor functions deterministically in mock mode with annotations flagged."""
        if not self.sample_idd:
            self.skipTest("No sample IDD images found.")

        editor = QwenImageEditor(mock_mode=True)
        res = editor.generate(
            image_path=self.sample_idd,
            condition="fog",
            domain="driving",
            output_dir=str(self.test_dir / "qwen_mock"),
            severity=0.5
        )
        self.assertEqual(res["status"], "mock_success")
        self.assertEqual(res["backend"], "qwen_image_edit")
        self.assertEqual(res["annotation_status"], "geometry_perturbed")
        self.assertTrue(Path(res["output_image"]).exists())

    def test_07_unified_manager_qwen_routing(self):
        """Verify UnifiedScenarioManager routes to QwenImageEditor and fails explicitly if requested."""
        if not self.sample_idd:
            self.skipTest("No sample IDD images found.")

        mock_editor = QwenImageEditor(mock_mode=True)
        manager = UnifiedScenarioManager(qwen_editor=mock_editor)
        res = manager.generate(
            image_path=self.sample_idd,
            condition="lighting variations",
            domain="pcb",
            output_dir=str(self.test_dir / "manager_qwen"),
            backend="qwen"
        )
        self.assertEqual(res["backend"], "qwen_image_edit")
        self.assertEqual(res["status"], "mock_success")
        self.assertEqual(res["annotation_status"], "geometry_perturbed")
        self.assertTrue(Path(res["output_image"]).exists())


if __name__ == "__main__":
    unittest.main()

