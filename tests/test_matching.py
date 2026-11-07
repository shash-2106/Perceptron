import tempfile
import json
import unittest
import tempfile
import json
from pathlib import Path

from src.perception.matching import intersection_over_union, match_detections
from src.perception.judge import VLMJudge


def box(cls, coords, confidence=0.9):
    return {"class_id": cls, "bbox_xyxy": coords, "confidence": confidence}


class MatchingTests(unittest.TestCase):
    def test_iou_identical_boxes(self):
        self.assertAlmostEqual(intersection_over_union([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_correct_detection(self):
        result = match_detections([box(0, [0, 0, 10, 10])], [box(0, [0, 0, 10, 10])])
        self.assertFalse(result["is_failure"])
        self.assertEqual(len(result["matches"]), 1)

    def test_missed_detection(self):
        result = match_detections([], [box(0, [0, 0, 10, 10])])
        self.assertEqual(result["failure_counts"], {"missed_detection": 1})

    def test_false_positive(self):
        result = match_detections([box(0, [20, 20, 30, 30])], [])
        self.assertEqual(result["failure_counts"], {"false_positive": 1})

    def test_wrong_class_is_not_fp_plus_fn(self):
        result = match_detections([box(1, [0, 0, 10, 10])], [box(0, [0, 0, 10, 10])])
        self.assertEqual(result["failure_counts"], {"wrong_class": 1})

    def test_localization_error(self):
        result = match_detections(
            [box(0, [0, 0, 10, 10])],
            [box(0, [5, 0, 15, 10])],
            iou_threshold=0.6,
            localization_iou_threshold=0.1,
        )
        self.assertEqual(result["failure_counts"], {"localization_error": 1})

    def test_duplicate_detection(self):
        result = match_detections(
            [box(0, [0, 0, 10, 10]), box(0, [0, 0, 10, 10])],
            [box(0, [0, 0, 10, 10])],
        )
        self.assertEqual(result["failure_counts"], {"duplicate_detection": 1})

    def test_one_to_one_matching(self):
        result = match_detections(
            [box(0, [0, 0, 10, 10]), box(0, [0, 0, 10, 10])],
            [box(0, [0, 0, 10, 10]), box(0, [20, 20, 30, 30])],
        )
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(result["failure_counts"]["missed_detection"], 1)
        self.assertEqual(result["failure_counts"]["duplicate_detection"], 1)

    def test_invalid_box_rejected(self):
        with self.assertRaises(ValueError):
            match_detections([box(0, [0, 0, 0, 10])], [])

    def test_judge_requires_existing_image(self):
        judge = VLMJudge()
        with self.assertRaises(FileNotFoundError):
            judge.evaluate("missing-image.jpg", [], [])


    def test_vlm_adjudicator_can_verify_candidate(self):
        class StubAdjudicator:
            def adjudicate(self, image_path, predictions, ground_truth, deterministic_analysis):
                self.called = True
                return {
                    "status": "verified_failure",
                    "requires_human_review": False,
                    "decisions": [{"error_type": "missed_detection", "decision": "confirmed"}],
                    "reasoning": "The object is visible in the image.",
                }

        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "sample.jpg"
            image_path.write_bytes(b"test-image")
            adapter = StubAdjudicator()
            judge = VLMJudge(adjudicator=adapter)
            result = judge.evaluate(
                image_path,
                predictions=[],
                ground_truth=[box(0, [0, 0, 10, 10])],
            )
            self.assertEqual(result["status"], "verified_failure")
            self.assertTrue(adapter.called)
            self.assertFalse(result["requires_human_review"])

    def test_vlm_uncertainty_requires_human_review(self):
        class StubAdjudicator:
            def adjudicate(self, **kwargs):
                return {
                    "status": "uncertain",
                    "requires_human_review": True,
                    "reasoning": "Image is ambiguous.",
                }

        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "sample.jpg"
            image_path.write_bytes(b"test-image")
            result = VLMJudge(adjudicator=StubAdjudicator()).evaluate(
                image_path,
                predictions=[],
                ground_truth=[box(0, [0, 0, 10, 10])],
            )
            self.assertEqual(result["status"], "uncertain")
            self.assertTrue(result["requires_human_review"])

    def test_vlm_invalid_status_rejected(self):
        class StubAdjudicator:
            def adjudicate(self, **kwargs):
                return {"status": "looks_bad"}

        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "sample.jpg"
            image_path.write_bytes(b"test-image")
            with self.assertRaises(ValueError):
                VLMJudge(adjudicator=StubAdjudicator()).evaluate(
                    image_path,
                    predictions=[],
                    ground_truth=[box(0, [0, 0, 10, 10])],
                )


    def test_groq_adapter_builds_multimodal_request(self):
        from unittest.mock import patch, Mock
        from src.perception.judge import GroqVLMAdjudicator

        fake_response = Mock()
        fake_response.raise_for_status.return_value = None
        fake_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps({
                "status": "verified_failure",
                "requires_human_review": False,
                "decisions": [{
                    "failure_index": 0,
                    "decision": "confirmed",
                    "reason": "The annotated object is visible.",
                }],
                "annotation_issue": False,
                "reasoning": "Confirmed.",
            })}}]
        }
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "sample.png"
            image_path.write_bytes(b"fake-png-bytes")
            analysis = match_detections([], [box(0, [0, 0, 10, 10])])
            with patch("src.perception.judge.requests.post", return_value=fake_response) as post:
                adapter = GroqVLMAdjudicator(api_key="test-key")
                result = adapter.adjudicate(str(image_path), [], [box(0, [0, 0, 10, 10])], analysis)
                self.assertEqual(result["status"], "verified_failure")
                self.assertEqual(result["provider"], "groq")
                payload = post.call_args.kwargs["json"]
                self.assertEqual(payload["model"], "qwen/qwen3.8-27b")
                self.assertEqual(payload["response_format"], {"type": "json_object"})
                self.assertEqual(payload["messages"][1]["content"][1]["type"], "image_url")

    def test_groq_adapter_marks_missing_decision_uncertain(self):
        from unittest.mock import patch, Mock
        from src.perception.judge import GroqVLMAdjudicator

        fake_response = Mock()
        fake_response.raise_for_status.return_value = None
        fake_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps({
                "status": "verified_failure",
                "decisions": [],
                "annotation_issue": False,
                "reasoning": "No decisions.",
            })}}]
        }
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "sample.png"
            image_path.write_bytes(b"fake-png-bytes")
            analysis = match_detections([], [box(0, [0, 0, 10, 10])])
            with patch("src.perception.judge.requests.post", return_value=fake_response):
                result = GroqVLMAdjudicator(api_key="test-key").adjudicate(
                    str(image_path), [], [box(0, [0, 0, 10, 10])], analysis
                )
            self.assertEqual(result["status"], "uncertain")
            self.assertTrue(result["requires_human_review"])

if __name__ == "__main__":
        unittest.main()
