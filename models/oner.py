"""
OneR – klasifikues me nje karakteristike.

Karakteristika me e mire zgjidhet me F1-macro dhe validim te kryqezuar 5-fold
vetem brenda grupit te trajnimit. Test set perdoret vetem ne fund,
per vleresimin perfundimtar.
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def _build_rules(train_bins, y_train):
    """Krijon nje rregull shumice per secilin interval te vezhguar."""
    rules = {}

    for bin_number in np.unique(train_bins):
        labels = y_train[train_bins == bin_number]
        rules[int(bin_number)] = pd.Series(labels).mode()[0]

    return rules


def _predict_with_rules(bins, rules, default_class):
    """Parashikon klasen sipas rregullave; perdor default per interval te panjohur."""
    return np.asarray([
        rules.get(int(bin_number), default_class)
        for bin_number in bins
    ])


def train_one_r(X_train, X_test, y_train, y_test, n_bins=5):
    """
    Trajnon OneR dhe e vlereson ne test set.

    Kthen:
        best_model: discretizer, rregullat dhe rezultatet e validimit
        best_feature: karakteristika e zgjedhur
        test_predictions: parashikimet per X_test
    """
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    if n_bins < 2:
        raise ValueError("n_bins duhet te jete se paku 2.")

    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Numri i rreshtave ne X dhe y nuk perputhet.")

    # Validimi behet vetem ne train set, per te shmangur perdorimin
    # e informacionit nga test set gjate zgjedhjes se karakteristikes.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    best_feature = None
    best_cv_f1_macro = -1.0

    print("\n========== ONE R: ZGJEDHJA E KARAKTERISTIKES ==========")
    print("Validimi: Stratified 5-Fold; kriteri i zgjedhjes: F1-macro")

    # Secila karakteristike testohet veçmas.
    for feature in X_train.columns:
        fold_scores = []

        for train_indices, validation_indices in cv.split(X_train, y_train):
            X_fold_train = X_train.iloc[train_indices][[feature]]
            X_fold_validation = X_train.iloc[validation_indices][[feature]]
            y_fold_train = y_train[train_indices]
            y_fold_validation = y_train[validation_indices]

            # Discretizer trajnohet vetem ne fold-in e trajnimit.
            discretizer = KBinsDiscretizer(
                n_bins=n_bins,
                encode="ordinal",
                strategy="quantile"
            )

            fold_train_bins = discretizer.fit_transform(
                X_fold_train
            ).astype(int).ravel()

            fold_validation_bins = discretizer.transform(
                X_fold_validation
            ).astype(int).ravel()

            rules = _build_rules(fold_train_bins, y_fold_train)
            default_class = pd.Series(y_fold_train).mode()[0]

            validation_predictions = _predict_with_rules(
                fold_validation_bins,
                rules,
                default_class
            )

            fold_scores.append(
                f1_score(
                    y_fold_validation,
                    validation_predictions,
                    average="macro",
                    zero_division=0
                )
            )

        mean_cv_f1_macro = float(np.mean(fold_scores))

        print(
            f"{feature}: F1-macro mesatare CV = "
            f"{mean_cv_f1_macro * 100:.2f}%"
        )

        # Ne rast barazimi, ruhet karakteristika e pare sipas renditjes.
        if mean_cv_f1_macro > best_cv_f1_macro:
            best_cv_f1_macro = mean_cv_f1_macro
            best_feature = feature

    # Pasi zgjidhet karakteristika, modeli final trajnohet ne te gjithe
    # train set. Test set nuk eshte perdorur ne kete proces.
    final_discretizer = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy="quantile"
    )

    final_train_bins = final_discretizer.fit_transform(
        X_train[[best_feature]]
    ).astype(int).ravel()

    final_rules = _build_rules(final_train_bins, y_train)
    default_class = pd.Series(y_train).mode()[0]

    # Accuracy ne train shfaqet vetem si informacion, jo per zgjedhjen
    # e karakteristikes.
    train_predictions = _predict_with_rules(
        final_train_bins,
        final_rules,
        default_class
    )
    train_accuracy = accuracy_score(y_train, train_predictions)

    best_model = {
        "discretizer": final_discretizer,
        "rules": final_rules,
        "default_class": default_class,
        "cv_f1_macro": best_cv_f1_macro,
        "train_accuracy": train_accuracy,
        "n_bins": n_bins,
    }

    # Vleresimi perfundimtar behet ne test set vetem pasi modeli eshte zgjedhur.
    test_bins = final_discretizer.transform(
        X_test[[best_feature]]
    ).astype(int).ravel()

    test_predictions = _predict_with_rules(
        test_bins,
        final_rules,
        default_class
    )

    test_accuracy = accuracy_score(y_test, test_predictions)

    print("\n========== REZULTATET ONE R ==========")
    print("Karakteristika e zgjedhur:", best_feature)
    print(f"F1-macro mesatare CV: {best_cv_f1_macro * 100:.2f}%")
    print(f"Accuracy ne Train (informuese): {train_accuracy * 100:.2f}%")
    print(f"Accuracy ne Test: {test_accuracy * 100:.2f}%")

    # Shfaqja e intervaleve dhe rregullave te mesuara.
    print("\nRregullat e klasifikimit:")
    edges = final_discretizer.bin_edges_[0]

    for bin_number, predicted_class in sorted(final_rules.items()):
        lower = edges[bin_number]
        upper = edges[bin_number + 1]
        print(
            f"Intervali [{lower:.4f}, {upper:.4f}] "
            f"-> {predicted_class}"
        )

    print(
        f"Vlera jashte intervaleve te mesuara "
        f"-> {default_class} (klasa shumice ne Train)"
    )

    print("\nConfusion Matrix (renditja B, M):")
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
            target_names=["Beninj (B)", "Malinj (M)"],
            zero_division=0
        )
    )

    return best_model, best_feature, test_predictions
