import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from lambda_src import model


def grouped_shot(row):
    raw = json.loads(row.to_json())
    shot = {key: raw[key] for key in ("x", "y", "period")}
    for group, choices in {
        "bodyPart": ("LeftFoot", "RightFoot", "Head", "OtherBodyPart"),
        "playType": (
            "DirectCorner",
            "RegularPlay",
            "FromCorner",
            "SetPiece",
            "DirectFreekick",
            "ThrowinSetPiece",
            "Penalty",
            "FastBreak",
        ),
    }.items():
        shot[group] = next((choice for choice in choices if raw[choice]), None)
    for group, choices in {
        "technique": ("FirstTouch", "Volley"),
        "chance": ("BigChance", "OneOnOne"),
        "buildUp": ("Assisted", "IndividualPlay", "KeyPass"),
    }.items():
        shot[group] = [choice for choice in choices if raw[choice]]
    return shot


@pytest.fixture(scope="module")
def notebook_reference():
    data = pd.read_csv(model.DATA_PATH)
    data = data.loc[data["OwnGoal"].ne(True)].drop(columns=["OwnGoal", "Zone"])
    data = data.fillna(0)
    typed_flags = (
        "Assisted IndividualPlay RegularPlay LeftFoot RightFoot FromCorner FirstTouch "
        "Head BigChance SetPiece Volley FastBreak ThrowinSetPiece Penalty OneOnOne "
        "KeyPass OtherBodyPart"
    ).split()
    data = data.astype(
        {
            "x": float,
            "y": float,
            "is_goal": bool,
            "period": str,
            **dict.fromkeys(typed_flags, bool),
        }
    )
    data["ShotDistance"] = np.sqrt((data["x"] - 100) ** 2 + (data["y"] - 50) ** 2)
    data = pd.get_dummies(data, columns=["period"])
    features, target = data.drop(columns=["is_goal"]), data["is_goal"]
    x_train, _, y_train, _ = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    reference = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    return features, target, reference


def test_training_features_match_notebook(notebook_reference):
    raw = pd.read_csv(model.DATA_PATH)
    features, target = model.prepare_training_data(raw)
    expected_features, expected_target, _ = notebook_reference
    pd.testing.assert_frame_equal(features, expected_features, check_dtype=False)
    pd.testing.assert_series_equal(target, expected_target)
    assert len(features) == len(raw) - raw["OwnGoal"].eq(True).sum()


def test_grouped_inputs_preserve_every_training_row(notebook_reference):
    raw = pd.read_csv(model.DATA_PATH)
    usable = raw.loc[raw["OwnGoal"].ne(True)]
    normalized = pd.DataFrame(
        [model.validate_shot(grouped_shot(row)) for _, row in usable.iterrows()],
        index=usable.index,
    )
    expected_features, _, _ = notebook_reference
    pd.testing.assert_frame_equal(
        model.build_features(normalized), expected_features, check_dtype=False
    )


def test_predictions_match_notebook(trained_model, notebook_reference, monkeypatch):
    expected_features, _, reference = notebook_reference
    monkeypatch.setattr(model, "get_model", lambda: trained_model)
    np.testing.assert_allclose(trained_model.coef_, reference.coef_, rtol=1e-12, atol=1e-12)
    raw = pd.read_csv(model.DATA_PATH)
    usable = raw.loc[raw["OwnGoal"].ne(True)]
    samples = pd.concat(
        [
            usable.groupby("period").head(3),
            usable.loc[usable["DirectCorner"].eq(True)].head(1),
            usable.loc[usable["DirectFreekick"].eq(True)].head(1),
        ]
    )
    for index, row in samples.iterrows():
        shot = grouped_shot(row)
        expected = reference.predict_proba(expected_features.loc[[index]])[0, 1]
        assert model.predict_goal_probability(shot) == pytest.approx(expected, abs=1e-12)


def test_optional_groups_use_notebook_zero_fill(trained_model, monkeypatch):
    monkeypatch.setattr(model, "get_model", lambda: trained_model)
    shot = {"x": 90, "y": 50, "period": "FirstHalf"}
    omitted = model.predict_goal_probability(shot)
    for groups in (
        {
            "bodyPart": None,
            "playType": None,
            "technique": None,
            "chance": None,
            "buildUp": None,
        },
        {"technique": [], "chance": [], "buildUp": []},
    ):
        explicit = {**shot, **groups}
        assert model.predict_goal_probability(explicit) == omitted
    assert 0 <= omitted <= 1


@pytest.mark.parametrize(
    "update",
    [
        {"x": -1},
        {"x": True},
        {"x": float("nan")},
        {"y": float("inf")},
        {"y": 101},
        {"period": "ExtraTime"},
        {"bodyPart": ["LeftFoot", "Head"]},
        {"bodyPart": True},
        {"bodyPart": "Foot"},
        {"playType": "OpenPlay"},
        {"playType": ["RegularPlay", "Penalty"]},
        {"technique": "Volley"},
        {"technique": ["BicycleKick"]},
        {"technique": [None]},
        {"chance": ["Volley"]},
        {"buildUp": {"Assisted": True}},
        {"BuildUp": ["Assisted"]},
        {"Head": True},
        {"bodyPart": "LeftFoot", "RightFoot": True},
        {"is_goal": True},
    ],
)
def test_invalid_shots_do_not_start_training(update, monkeypatch):
    def unexpected_training():
        pytest.fail("Invalid requests must not trigger training.")

    monkeypatch.setattr(model, "get_model", unexpected_training)
    with pytest.raises(model.InvalidShot):
        model.predict_goal_probability({"x": 90, "y": 50, "period": "FirstHalf", **update})


@pytest.mark.parametrize("shot", [None, [], {}, {"x": 90, "y": 50}])
def test_missing_or_non_object_shots_are_rejected(shot):
    with pytest.raises(model.InvalidShot):
        model.validate_shot(shot)
