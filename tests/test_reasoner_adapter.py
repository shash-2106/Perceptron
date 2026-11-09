import base64
from pathlib import Path

from src.reasoning.cosmos_reasoner import CosmosReasonerClient


class FakeResponse:
    ok = True

    def json(self):
        return {"choices": [{"message": {"content": '{"scene_conditions":["fog"],"uncertainty":"medium"}'}}]}


class FakeSession:
    def __init__(self):
        self.call = None

    def post(self, endpoint, **kwargs):
        self.call = (endpoint, kwargs)
        return FakeResponse()


def test_reasoner_sends_image_and_marks_result_non_ground_truth(tmp_path: Path):
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"fake-jpeg-bytes")
    session = FakeSession()
    client = CosmosReasonerClient(
        api_key="test-key",
        endpoint="http://localhost:8000/v1/chat/completions",
        model="cosmos-reasoner-test",
        session=session,
    )
    result = client.analyze_image(image)
    endpoint, kwargs = session.call
    assert endpoint.endswith("/v1/chat/completions")
    image_url = kwargs["json"]["messages"][0]["content"][1]["image_url"]["url"]
    assert base64.b64decode(image_url.split(",", 1)[1]) == b"fake-jpeg-bytes"
    assert result["analysis_json"]["scene_conditions"] == ["fog"]
    assert result["is_ground_truth"] is False
    assert result["requires_external_verification"] is True
