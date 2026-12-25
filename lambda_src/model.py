"""Preprocessing, training, and prediction extracted from Model.ipynb."""

import json
import logging
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "xg_model.csv"
PERIODS = ("FirstHalf", "SecondHalf")
PENALTY_SPOT = (88.5, 50.0)
SHOT_FLAGS = (
    "Assisted",
    "IndividualPlay",
    "RegularPlay",
    "LeftFoot",
    "RightFoot",
    "FromCorner",
    "FirstTouch",
    "Head",
    "BigChance",
    "SetPiece",
    "Volley",
    "FastBreak",
    "ThrowinSetPiece",
    "Penalty",
    "OneOnOne",
    "KeyPass",
    "DirectFreekick",
    "OtherBodyPart",
    "DirectCorner",
)
INPUT_COLUMNS = ("x", "y", "period", *SHOT_FLAGS)
SINGLE_CHOICE_GROUPS = {
    "bodyPart": ("LeftFoot", "RightFoot", "Head", "OtherBodyPart"),
    "playType": (
        "RegularPlay",
        "FromCorner",
        "DirectCorner",
        "SetPiece",
        "DirectFreekick",
        "ThrowinSetPiece",
        "Penalty",
    ),
}
MULTI_CHOICE_GROUPS = {
    "technique": ("FirstTouch", "Volley"),
    "chance": ("BigChance", "OneOnOne", "FastBreak"),
    "buildUp": ("Assisted", "IndividualPlay", "KeyPass"),
}
REQUEST_FIELDS = ("x", "y", "period", *SINGLE_CHOICE_GROUPS, *MULTI_CHOICE_GROUPS)


class InvalidShot(ValueError):
    """The request does not describe a supported shot."""


def validate_shot(shot: object) -> dict:
    if not isinstance(shot, dict):
        raise InvalidShot("The request body must be a JSON object describing one shot.")

    missing = {"x", "y", "period"} - shot.keys()
    if missing:
        raise InvalidShot(f"Missing required fields: {', '.join(sorted(missing))}.")
    unknown = shot.keys() - set(REQUEST_FIELDS)
    if unknown:
        raise InvalidShot(f"Unknown fields: {', '.join(sorted(unknown))}.")

    normalized = {}
    for coordinate in ("x", "y"):
        value = shot[coordinate]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 100
        ):
            raise InvalidShot(f"{coordinate} must be a finite number from 0 to 100.")
        normalized[coordinate] = float(value)

    if shot["period"] not in PERIODS:
        raise InvalidShot("period must be FirstHalf or SecondHalf.")
    normalized["period"] = shot["period"]
    normalized.update(dict.fromkeys(SHOT_FLAGS, False))

    for group, choices in SINGLE_CHOICE_GROUPS.items():
        value = shot.get(group)
        if value is None:
            continue
        if not isinstance(value, str) or value not in choices:
            raise InvalidShot(f"{group} must be one of: {', '.join(choices)}.")
        normalized[value] = True

    for group, choices in MULTI_CHOICE_GROUPS.items():
        values = shot.get(group)
        if values is None:
            continue
        if not isinstance(values, list) or any(
            not isinstance(value, str) or value not in choices for value in values
        ):
            raise InvalidShot(
                f"{group} must be a list containing only: {', '.join(choices)}."
            )
        for value in values:
            normalized[value] = True

    # The notebook's data marks direct corners with both corner flags.
    if normalized["DirectCorner"]:
        normalized["FromCorner"] = True

    if normalized["ThrowinSetPiece"]:
        normalized["SetPiece"] = True

    if normalized["Penalty"] or normalized["OneOnOne"]:
        normalized["BigChance"] = True

    if normalized["Penalty"]:
        normalized["x"], normalized["y"] = PENALTY_SPOT

    return normalized


def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    features = shots.loc[:, list(INPUT_COLUMNS)].copy().fillna(0)
    features = features.astype(
        {
            "x": float,
            "y": float,
            "period": str,
            **dict.fromkeys(SHOT_FLAGS, bool),
        }
    )
    features["ShotDistance"] = np.sqrt(
        (features["x"] - 100) ** 2 + (features["y"] - 50) ** 2
    )
    return pd.get_dummies(features, columns=["period"])


def prepare_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = data.loc[data["OwnGoal"].ne(True)].copy()
    # Selecting inputs also excludes Zone, OwnGoal, and the target from the model.
    features = build_features(data)
    target = data["is_goal"].fillna(0).astype(bool)
    return features, target


def train_model(data_path: Path = DATA_PATH) -> LogisticRegression:
    started = perf_counter()
    features, target = prepare_training_data(pd.read_csv(data_path))
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = {
        "training_rows": len(x_train),
        "test_rows": len(x_test),
        "log_loss": float(log_loss(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "training_seconds": perf_counter() - started,
    }
    logger.info("Model trained: %s", json.dumps(metrics))
    return model


@lru_cache(maxsize=1)
def get_model() -> LogisticRegression:
    """Train on the first valid request in each Lambda execution environment."""
    return train_model()


def predict_goal_probability(shot: object) -> float:
    normalized = validate_shot(shot)
    model = get_model()
    features = build_features(pd.DataFrame([normalized]))
    # A single shot has only one period dummy; retain both training columns.
    features = features.reindex(columns=model.feature_names_in_, fill_value=False)
    return float(model.predict_proba(features)[0, 1])
