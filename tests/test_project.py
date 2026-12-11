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
