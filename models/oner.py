"""OneR: klasifikues me nje karakteristike dhe perzgjedhje me CV."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer


def _build_rules(train_bins, y_train):
    """Meson klasen shumice per secilin interval; barazimi zgjidhet deterministikisht."""
    rules = {}
    for bin_number in np.unique(train_bins):
        labels = y_train[train_bins == bin_number]
        # pandas mode kthen vleren e pare te renditur kur ka barazim.
        rules[int(bin_number)] = pd.Series(labels).mode().iloc[0]
    return rules


def _predict_with_rules(bins, rules, default_class):
    """Parashikon sipas intervalit; per intervale te papara perdor klasen shumice."""
    return np.asarray([rules.get(int(value), default_class) for value in bins])


def _mean_std(values):
    """Kthen mesataren dhe devijimin standard te mostrës per rezultatet e fold-eve."""
    values = np.asarray(values, dtype=float)
    return float(np.mean(values)), float(np.std(values, ddof=1))


def _evaluate_feature(X_train, y_train, feature, cv, n_bins):
    """Vlereson nje karakteristike; discretizer pershtatet vecmas ne secilin fold."""
    fold_scores = {"f1_macro": [], "recall_b": [], "recall_m": []}
    for train_idx, valid_idx in cv.split(X_train, y_train):
        x_fold_train = X_train.iloc[train_idx][[feature]]
        x_fold_valid = X_train.iloc[valid_idx][[feature]]
        y_fold_train, y_fold_valid = y_train[train_idx], y_train[valid_idx]

        discretizer = KBinsDiscretizer(
            n_bins=n_bins, encode="ordinal", strategy="quantile"
        )
        train_bins = discretizer.fit_transform(x_fold_train).astype(int).ravel()
        valid_bins = discretizer.transform(x_fold_valid).astype(int).ravel()
        rules = _build_rules(train_bins, y_fold_train)
        default_class = pd.Series(y_fold_train).mode().iloc[0]
        predictions = _predict_with_rules(valid_bins, rules, default_class)

        fold_scores["f1_macro"].append(
            f1_score(y_fold_valid, predictions, average="macro", zero_division=0)
        )
        fold_scores["recall_b"].append(
            recall_score(y_fold_valid, predictions, pos_label="B", zero_division=0)
        )
        fold_scores["recall_m"].append(
            recall_score(y_fold_valid, predictions, pos_label="M", zero_division=0)
        )

    return {
        metric: _mean_std(scores)
        for metric, scores in fold_scores.items()
    }


def train_one_r(X_train, X_test, y_train, y_test, n_bins=5):
    """
    Zgjedh nje karakteristike sipas F1-macro dhe nje alternative sipas Recall(M).

    Te gjitha zgjedhjet behen vetem ne Train me Stratified 5-Fold CV.
    Test set perdoret vetem pasi karakteristikat jane zgjedhur.
    Barazimet ne rezultatin CV zgjidhen duke ruajtur karakteristiken e pare
    sipas rendit te kolonave ne X_train.
    """
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 2:
        raise ValueError("n_bins duhet te jete numer i plote se paku 2.")
    if not isinstance(X_train, pd.DataFrame) or not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_train dhe X_test duhet te jene pandas DataFrame.")
    if X_train.empty or X_train.shape[1] == 0:
        raise ValueError("X_train duhet te kete te pakten nje karakteristike.")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("X_train dhe X_test duhet te kene kolonat ne te njejtin rend.")
    if X_train.columns.has_duplicates:
        raise ValueError("Emrat e karakteristikave duhet te jene unik.")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Numri i rreshtave ne X dhe y nuk perputhet.")

    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    if set(np.unique(y_train)) != {"B", "M"} or set(np.unique(y_test)) != {"B", "M"}:
        raise ValueError("Etiketat e trajnimit dhe testimit duhet te jene B dhe M.")
    if min(np.sum(y_train == "B"), np.sum(y_train == "M")) < 5:
        raise ValueError("Secila klase ne Train duhet te kete te pakten 5 mostra per 5-fold CV.")

    try:
        train_values = X_train.to_numpy(dtype=float)
        test_values = X_test.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Te gjitha karakteristikat duhet te jene numerike.") from exc
    if not np.isfinite(train_values).all() or not np.isfinite(test_values).all():
        raise ValueError("Karakteristikat nuk duhet te permbajne NaN ose vlera infinite.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    print("\n========== ONE R: ZGJEDHJA E KARAKTERISTIKES ==========")
    print("Validimi: Stratified 5-Fold; kriteret: F1-macro dhe Recall(M)")

    for feature in X_train.columns:
        scores = _evaluate_feature(X_train, y_train, feature, cv, n_bins)
        cv_results[feature] = scores
        f1_mean, f1_std = scores["f1_macro"]
        recall_b_mean, recall_b_std = scores["recall_b"]
        recall_m_mean, recall_m_std = scores["recall_m"]
        print(
            f"{feature}: F1-macro CV = {f1_mean * 100:.2f}% "
            f"(±{f1_std * 100:.2f}) | Recall(B) = {recall_b_mean * 100:.2f}% "
            f"(±{recall_b_std * 100:.2f}) | Recall(M) = {recall_m_mean * 100:.2f}% "
            f"(±{recall_m_std * 100:.2f})"
        )

    # max() ruan kandidatin e pare ne rast barazimi: rendi i kolonave eshte tie-break.
    best_feature = max(
        X_train.columns, key=lambda name: cv_results[name]["f1_macro"][0]
    )
    best_recall_feature = max(
        X_train.columns, key=lambda name: cv_results[name]["recall_m"][0]
    )
    best_scores = cv_results[best_feature]
    recall_scores = cv_results[best_recall_feature]

    def fit_final(feature):
        discretizer = KBinsDiscretizer(
            n_bins=n_bins, encode="ordinal", strategy="quantile"
        )
        train_bins = discretizer.fit_transform(X_train[[feature]]).astype(int).ravel()
        rules = _build_rules(train_bins, y_train)
        default_class = pd.Series(y_train).mode().iloc[0]
        return discretizer, rules, default_class

    final_discretizer, final_rules, default_class = fit_final(best_feature)
    train_bins = final_discretizer.transform(X_train[[best_feature]]).astype(int).ravel()
    train_predictions = _predict_with_rules(train_bins, final_rules, default_class)
    train_accuracy = accuracy_score(y_train, train_predictions)

    test_bins = final_discretizer.transform(X_test[[best_feature]]).astype(int).ravel()
    test_predictions = _predict_with_rules(test_bins, final_rules, default_class)

    recall_discretizer, recall_rules, recall_default = fit_final(best_recall_feature)
    recall_test_bins = recall_discretizer.transform(
        X_test[[best_recall_feature]]
    ).astype(int).ravel()
    recall_test_predictions = _predict_with_rules(
        recall_test_bins, recall_rules, recall_default
    )

    recall_matrix = confusion_matrix(y_test, recall_test_predictions, labels=["B", "M"])
    main_matrix = confusion_matrix(y_test, test_predictions, labels=["B", "M"])

    best_model = {
        "discretizer": final_discretizer,
        "rules": final_rules,
        "default_class": default_class,
        "cv_f1_macro": best_scores["f1_macro"][0],
        "cv_f1_macro_std": best_scores["f1_macro"][1],
        "cv_recall_b": best_scores["recall_b"][0],
        "cv_recall_b_std": best_scores["recall_b"][1],
        "cv_recall_m": best_scores["recall_m"][0],
        "cv_recall_m_std": best_scores["recall_m"][1],
        "cv_folds": 5,
        "cv_tie_break": "first_feature_in_input_column_order",
        "cv_feature_scores": cv_results,
        "recall_selected_feature": best_recall_feature,
        "recall_selected_cv_f1_macro": recall_scores["f1_macro"][0],
        "recall_selected_cv_f1_macro_std": recall_scores["f1_macro"][1],
        "recall_selected_cv_recall_b": recall_scores["recall_b"][0],
        "recall_selected_cv_recall_b_std": recall_scores["recall_b"][1],
        "recall_selected_cv_recall_m": recall_scores["recall_m"][0],
        "recall_selected_cv_recall_m_std": recall_scores["recall_m"][1],
        "train_accuracy": train_accuracy,
        "n_bins": n_bins,
        "recall_selected_test_accuracy": accuracy_score(y_test, recall_test_predictions),
        "recall_selected_test_recall_m": recall_score(
            y_test, recall_test_predictions, pos_label="M", zero_division=0
        ),
        "recall_selected_test_f1_macro": f1_score(
            y_test, recall_test_predictions, average="macro", zero_division=0
        ),
        "recall_selected_test_false_positives": int(recall_matrix[0, 1]),
        "recall_selected_test_false_negatives": int(recall_matrix[1, 0]),
        "test_false_positives": int(main_matrix[0, 1]),
        "test_false_negatives": int(main_matrix[1, 0]),
    }

    print("\n========== REZULTATET ONE R ==========")
    print(f"Karakteristika sipas F1-macro: {best_feature}")
    print(
        f"CV F1-macro: {best_scores['f1_macro'][0] * 100:.2f}% "
        f"(±{best_scores['f1_macro'][1] * 100:.2f} pike perqindjeje)"
    )
    print(
        f"CV Recall(M): {best_scores['recall_m'][0] * 100:.2f}% "
        f"(±{best_scores['recall_m'][1] * 100:.2f})"
    )
    print(f"Accuracy Train (informuese): {train_accuracy * 100:.2f}%")
    print(f"Accuracy Test: {accuracy_score(y_test, test_predictions) * 100:.2f}%")
    print("\n--- Krahasimi i kritereve (metrikat CV raportohen vecmas) ---")
    print(
        f"F1-macro: {best_feature} | CV F1-macro "
        f"{best_scores['f1_macro'][0] * 100:.2f}% | "
        f"CV Recall(M) {best_scores['recall_m'][0] * 100:.2f}% | "
        f"Test Accuracy {accuracy_score(y_test, test_predictions) * 100:.2f}% | "
        f"Test Recall(M) {recall_score(y_test, test_predictions, pos_label='M') * 100:.2f}%"
    )
    print(
        f"Recall(M): {best_recall_feature} | CV Recall(M) "
        f"{recall_scores['recall_m'][0] * 100:.2f}% | "
        f"CV F1-macro {recall_scores['f1_macro'][0] * 100:.2f}% | "
        f"Test Accuracy {best_model['recall_selected_test_accuracy'] * 100:.2f}% | "
        f"Test Recall(M) {best_model['recall_selected_test_recall_m'] * 100:.2f}%"
    )

    print("\nRregullat e klasifikimit:")
    edges = final_discretizer.bin_edges_[0]
    for bin_number, predicted_class in sorted(final_rules.items()):
        print(
            f"Intervali [{edges[bin_number]:.4f}, {edges[bin_number + 1]:.4f}] "
            f"-> {predicted_class}"
        )
    print(f"Vlera jashte intervaleve te mesuara -> {default_class} (klasa shumice ne Train)")

    print("\nConfusion Matrix (renditja B, M):")
    print(main_matrix)
    print("\nClassification Report:")
    print(classification_report(
        y_test, test_predictions, labels=["B", "M"],
        target_names=["Beninj (B)", "Malinj (M)"], zero_division=0
    ))
    return best_model, best_feature, test_predictions
