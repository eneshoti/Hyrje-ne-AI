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
