"""Automated regression tests for the Breast Cancer Wisconsin project."""

import numpy as np
import pandas as pd
import pytest

import main
from models.oner import _build_rules, _predict_with_rules
from utils.results import save_results


def test_official_dataset_integrity():
    data = main.load_dataset()
    assert data.shape == (569, 32)
    assert data["Diagnosis"].value_counts().to_dict() == {"B": 357, "M": 212}
    assert data["ID"].is_unique
    features = data.drop(columns=["ID", "Diagnosis"])
    assert features.shape[1] == 30
    assert np.isfinite(features.to_numpy(dtype=float)).all()


def test_dataset_rejects_non_numeric_features(tmp_path, monkeypatch):
    data = pd.DataFrame(0.0, index=range(569), columns=main.COLUMNS)
    data["ID"] = np.arange(1, 570)
    data["Diagnosis"] = ["B"] * 357 + ["M"] * 212
    data.loc[0, "Radius_Mean"] = "invalid"
    dataset_path = tmp_path / "invalid.data"
    data.to_csv(dataset_path, header=False, index=False)
    monkeypatch.setattr(main, "DATASET_PATH", dataset_path)
    with pytest.raises(ValueError, match="numerike"):
        main.load_dataset()


def test_one_r_majority_rule_and_deterministic_tie():
    bins = np.array([0, 0, 1, 1, 2])
    labels = np.array(["B", "M", "B", "M", "M"])
    assert _build_rules(bins, labels) == {0: "B", 1: "B", 2: "M"}


def test_one_r_uses_default_for_unseen_intervals():
    predicted = _predict_with_rules(
        np.array([0, 1, 9]), {0: "B", 1: "M"}, "B"
    )
    assert predicted.tolist() == ["B", "M", "B"]


def test_metric_calculation_counts_fp_and_fn():
    y_test = pd.Series(["B", "B", "M", "M"])
    predictions = {"OneR": np.array(["B", "M", "B", "M"])}
    models = {"OneR": {"cv_f1_macro": 0.8}}
    metrics = main.build_metrics(y_test, predictions, models)
    row = metrics.iloc[0]
    assert row["Accuracy (%)"] == 50.0
    assert row["False Positives"] == 1
    assert row["False Negatives"] == 1
    assert row["CV F1-macro (%)"] == 80.0


def test_result_writer_saves_error_analysis(tmp_path):
    results = pd.DataFrame([{"Algoritmi": "OneR", "Accuracy (%)": 75.0}])
    y_test = pd.Series(["B", "M", "M"])
    predictions = {"OneR": np.array(["B", "B", "M"])}
    test_ids = pd.Series([101, 102, 103])
    save_results(
        results=results,
        y_test=y_test,
        predictions_by_algorithm=predictions,
        test_ids=test_ids,
        output_dir=tmp_path,
    )
    false_negatives = pd.read_csv(tmp_path / "false_negative_malignant.csv")
    misclassified = pd.read_csv(tmp_path / "misclassified_samples.csv")
    assert len(false_negatives) == 1
    assert int(false_negatives.iloc[0]["ID"]) == 102
    assert len(misclassified) == 1
    assert (tmp_path / "confusion_matrices" / "oner.png").is_file()
    assert len(list((tmp_path / "history").glob("run_*"))) == 1



def test_one_r_reports_cv_mean_and_standard_deviation():
    from models.oner import train_one_r

    rng = np.random.default_rng(42)
    y = np.array(["B", "M"] * 50)
    signal = np.where(y == "M", 2.0, 0.0) + rng.normal(0, 0.25, size=100)
    noise = rng.normal(size=100)
    X = pd.DataFrame({"signal": signal, "noise": noise})
    X_train, X_test = X.iloc[:80].copy(), X.iloc[80:].copy()
    y_train, y_test = y[:80], y[80:]

    model, feature, predictions = train_one_r(
        X_train, X_test, y_train, y_test
    )
    assert feature in X.columns
    assert len(predictions) == len(y_test)
    assert model["cv_folds"] == 5
    assert model["cv_f1_macro_std"] >= 0
    assert model["cv_recall_b_std"] >= 0
    assert model["cv_recall_m_std"] >= 0
    assert model["recall_selected_cv_f1_macro_std"] >= 0
    assert set(model["cv_feature_scores"]) == set(X.columns)
    assert model["cv_tie_break"] == "first_feature_in_input_column_order"


def test_one_r_rejects_invalid_bin_count():
    from models.oner import train_one_r

    X = pd.DataFrame({"feature": np.arange(20, dtype=float)})
    y = np.array(["B", "M"] * 10)
    with pytest.raises(ValueError, match="n_bins"):
        train_one_r(X.iloc[:16], X.iloc[16:], y[:16], y[16:], n_bins=1)



def test_prediction_input_builds_one_ordered_row():
    from utils.prediction import build_feature_frame

    names = ["Radius_Mean", "Texture_Mean"]
    frame = build_feature_frame(
        {"Texture_Mean": 12.5, "Radius_Mean": 14.2}, names
    )
    assert frame.columns.tolist() == names
    assert frame.shape == (1, 2)
    assert frame.iloc[0].tolist() == [14.2, 12.5]


@pytest.mark.parametrize(
    "values",
    [
        {"Radius_Mean": 1.0},
        {"Radius_Mean": 1.0, "Texture_Mean": 2.0, "unexpected": 3.0},
        {"Radius_Mean": float("nan"), "Texture_Mean": 2.0},
        {"Radius_Mean": float("inf"), "Texture_Mean": 2.0},
        {"Radius_Mean": -1.0, "Texture_Mean": 2.0},
        {"Radius_Mean": "not-a-number", "Texture_Mean": 2.0},
    ],
)
def test_prediction_input_rejects_invalid_values(values):
    from utils.prediction import build_feature_frame

    with pytest.raises(ValueError):
        build_feature_frame(values, ["Radius_Mean", "Texture_Mean"])
