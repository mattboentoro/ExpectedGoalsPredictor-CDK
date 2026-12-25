import base64
import json
from unittest.mock import Mock

import pytest

from lambda_src import handler, model

SHOT = {"x": 90, "y": 50, "period": "FirstHalf", "bodyPart": "RightFoot"}


def test_cold_start_training_is_reused_for_warm_requests(trained_model, monkeypatch):
    train = Mock(return_value=trained_model)
    monkeypatch.setattr(model, "train_model", train)
    model.get_model.cache_clear()
    try:
        first = handler.lambda_handler({"body": json.dumps(SHOT)}, None)
        encoded = base64.b64encode(json.dumps(SHOT).encode()).decode()
        second = handler.lambda_handler({"body": encoded, "isBase64Encoded": True}, None)
        assert first == second
        assert first["statusCode"] == 200
        assert first["headers"]["Content-Type"] == "application/json"
        body = json.loads(first["body"])
        assert set(body) == {"goalProbability"}
        assert 0 <= body["goalProbability"] <= 1
        train.assert_called_once_with()
    finally:
        model.get_model.cache_clear()


@pytest.mark.parametrize(
    "event",
    [
        {},
        {"body": ""},
        {"body": "{}"},
        {"body": "null"},
        {"body": "[]"},
        {"body": "not JSON"},
        {"body": {"x": 90}},
        {"body": "not base64!", "isBase64Encoded": True},
        {"body": base64.b64encode(b"\xff").decode(), "isBase64Encoded": True},
        {"body": json.dumps({**SHOT, "technique": "Volley"})},
        {"body": json.dumps({**SHOT, "BodyPart": "RightFoot"})},
        {"body": json.dumps({**SHOT, "RightFoot": True})},
    ],
)
def test_invalid_http_requests_return_400_without_training(event, monkeypatch):
    train = Mock(side_effect=AssertionError("Training must not run."))
    monkeypatch.setattr(model, "get_model", train)
    result = handler.lambda_handler(event, None)
    assert result["statusCode"] == 400
    assert json.loads(result["body"])["error"]
    train.assert_not_called()


def test_training_failure_is_not_exposed_to_the_client(monkeypatch):
    monkeypatch.setattr(
        model, "get_model", Mock(side_effect=RuntimeError("Internal training details"))
    )
    result = handler.lambda_handler({"body": json.dumps(SHOT)}, None)
    assert result["statusCode"] == 500
    assert json.loads(result["body"]) == {"error": "Unable to calculate a prediction."}
