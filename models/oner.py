
import numpy as np
import pandas as pd

from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def train_one_r(X_train, X_test, y_train, y_test, n_bins=5):

    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    best_feature = None
    best_accuracy = -1
    best_model = None

    # Testojme secilen karakteristike veçmas
    for feature in X_train.columns:

        # Diskretizimi: ndajme karakteristiken ne 5 intervale
        discretizer = KBinsDiscretizer(
            n_bins=n_bins,
            encode="ordinal",
            strategy="quantile"
        )

        train_bins = discretizer.fit_transform(
            X_train[[feature]]
        ).astype(int).ravel()

        # Krijojme nje rregull per secilin interval
        rules = {}

        for bin_number in np.unique(train_bins):

            labels = y_train[train_bins == bin_number]

            # Klasa qe paraqitet me shpesh
            majority_class = pd.Series(labels).mode()[0]

            rules[bin_number] = majority_class

        # Parashikimet ne te dhenat e trajnimit
        train_predictions = np.array([
            rules[b] for b in train_bins
        ])

        accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        # Ruajme karakteristiken me te mire
        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_feature = feature

            best_model = {
                "discretizer": discretizer,
                "rules": rules
            }

    # Testojme karakteristiken e zgjedhur
    test_bins = best_model["discretizer"].transform(
        X_test[[best_feature]]
    ).astype(int).ravel()

    # Per intervalet qe nuk jane pare ne trajnim,
    # perdorim klasen shumice te train set-it
    default_class = pd.Series(y_train).mode()[0]

    test_predictions = np.array([
        best_model["rules"].get(b, default_class)
        for b in test_bins
    ])

    # Rezultatet
    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    print("\n========== ONE R RESULTS ==========")

    print("Best feature:", best_feature)

    print("Training Accuracy:",
          round(best_accuracy * 100, 2), "%")

    print("Testing Accuracy:",
          round(test_accuracy * 100, 2), "%")

    # Shfaqim rregullat
    print("\nClassification Rules:")

    edges = best_model["discretizer"].bin_edges_[0]

    for bin_number, predicted_class in sorted(
        best_model["rules"].items()
    ):

        lower = edges[bin_number]
        upper = edges[bin_number + 1]

        print(
            f"{lower:.3f} - {upper:.3f} "
            f"--> {predicted_class}"
        )

    # Confusion Matrix
    print("\nConfusion Matrix (B, M):")

    print(
        confusion_matrix(
            y_test,
            test_predictions,
            labels=["B", "M"]
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            labels=["B", "M"],
            zero_division=0
        )
    )

    return best_model, best_feature, test_predictions
