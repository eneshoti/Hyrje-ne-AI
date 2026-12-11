"""Pergatitja e modeleve per demonstrimin me mostra te Test Set."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from main import RANDOM_STATE, build_metrics, load_dataset
from models.knn import run_knn
from models.oner import train_one_r
from models.naive_bayes import train_naive_bayes
from models.decision_tree import train_decision_tree
from models.random_forest import train_random_forest


def predict_one_r(model, feature_name, samples):
    """Parashikon me rregullat OneR te mesuara vetem nga Train Set."""
    bins = model["discretizer"].transform(samples[[feature_name]]).astype(int).ravel()
    return np.asarray([
        model["rules"].get(int(bin_number), model["default_class"])
        for bin_number in bins
    ])


def train_prediction_lab():
    """Trajnon te pese modelet me te njejten ndarje Train/Test te projektit."""
    data = load_dataset()
    X = data.drop(columns=["ID", "Diagnosis"])
    y = data["Diagnosis"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = {}
    predictions = {}

    models["KNN"], predictions["KNN"] = run_knn(
        X_train, X_test, y_train, y_test
    )
    models["OneR"], one_r_feature, predictions["OneR"] = train_one_r(
        X_train, X_test, y_train, y_test
    )
    models["Naive Bayes"], predictions["Naive Bayes"] = train_naive_bayes(
        X_train, X_test, y_train, y_test
    )
    models["Decision Tree"], predictions["Decision Tree"] = train_decision_tree(
        X_train, X_test, y_train, y_test
    )
    models["Random Forest"], predictions["Random Forest"] = train_random_forest(
        X_train, X_test, y_train, y_test
    )

    metrics = build_metrics(y_test, predictions, models)
    test_rows = data.loc[X_test.index].copy().reset_index(drop=True)
    test_features = X_test.reset_index(drop=True)
    test_labels = y_test.reset_index(drop=True)

    return {
        "data": data,
        "test_rows": test_rows,
        "test_features": test_features,
        "test_labels": test_labels,
        "models": models,
        "predictions": predictions,
        "metrics": metrics,
        "one_r_feature": one_r_feature,
        "feature_names": list(X.columns),
    }


def predict_sample(lab, sample):
    """Kthen parashikimet e pese modeleve per nje moster te vetme."""
    sample_frame = pd.DataFrame([sample], columns=lab["feature_names"])
    output = {}
    for name, model in lab["models"].items():
        if name == "OneR":
            output[name] = str(
                predict_one_r(model, lab["one_r_feature"], sample_frame)[0]
            )
        else:
            output[name] = str(model.predict(sample_frame)[0])
    return output
