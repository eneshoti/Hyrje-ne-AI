"""Teste per pershkrimet edukative te dashboard-it."""

import pytest

from main import COLUMNS
from utils.education import ALGORITHMS, describe_feature


def test_all_30_dataset_features_have_explanations():
    features = [name for name in COLUMNS if name not in {"ID", "Diagnosis"}]
    descriptions = [describe_feature(name) for name in features]
    assert len(descriptions) == 30
    assert len({item["name"] for item in descriptions}) == 30


def test_all_five_algorithms_have_complete_explanations():
    assert len(ALGORITHMS) == 5
    for explanation in ALGORITHMS.values():
        assert {"what", "how", "strength", "limit"} <= set(explanation)


def test_unknown_feature_name_is_rejected():
    with pytest.raises(ValueError, match="panjohur"):
        describe_feature("Unknown_Mean")



def test_manual_input_builds_one_row_with_all_30_features():
    from utils.prediction import build_feature_frame

    features = [
        name for name in COLUMNS if name not in {"ID", "Diagnosis"}
    ]
    values = {name: 1.25 for name in features}
    frame = build_feature_frame(values, features)

    assert frame.shape == (1, 30)
    assert list(frame.columns) == features
    assert frame.iloc[0].tolist() == [1.25] * 30


def test_manual_input_rejects_missing_features():
    from utils.prediction import build_feature_frame

    features = [
        name for name in COLUMNS if name not in {"ID", "Diagnosis"}
    ]
    values = {name: 1.0 for name in features[:-1]}

    with pytest.raises(ValueError, match="Mungojne"):
        build_feature_frame(values, features)


@pytest.mark.parametrize("invalid_value", [-0.1, float("nan"), float("inf"), None])
def test_manual_input_rejects_invalid_numeric_values(invalid_value):
    from utils.prediction import build_feature_frame

    features = [
        name for name in COLUMNS if name not in {"ID", "Diagnosis"}
    ]
    values = {name: 1.0 for name in features}
    values[features[0]] = invalid_value

    with pytest.raises(ValueError):
        build_feature_frame(values, features)
