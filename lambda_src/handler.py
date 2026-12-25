"""API Gateway HTTP API (payload v2) entry point."""

import base64
import binascii
import json
import logging

from .model import InvalidShot, predict_goal_probability

logger = logging.getLogger(__name__)


def _response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, allow_nan=False),
        "isBase64Encoded": False,
    }


def lambda_handler(event: dict, context: object) -> dict:
    try:
        body = event.get("body")
        if not isinstance(body, str) or not body:
            raise InvalidShot("A JSON request body is required.")

        if event.get("isBase64Encoded", False):
            try:
                body = base64.b64decode(body, validate=True).decode("utf-8")
            except (binascii.Error, UnicodeError, ValueError) as error:
                raise InvalidShot(
                    "The body must contain valid base64-encoded JSON."
                ) from error

        try:
            shot = json.loads(body)
        except (ValueError, RecursionError) as error:
            raise InvalidShot("The request body must contain valid JSON.") from error

        probability = predict_goal_probability(shot)
        return _response(200, {"goal_probability": probability})
    except InvalidShot as error:
        return _response(400, {"error": str(error)})
    except Exception:
        logger.exception("Prediction failed.")
        return _response(500, {"error": "Unable to calculate a prediction."})
