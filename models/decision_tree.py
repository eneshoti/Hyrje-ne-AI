"""Decision Tree me zgjedhje te parametrave permes Stratified 5-Fold CV."""

import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)



def train_decision_tree(X_train, X_test, y_train, y_test):
    """Zgjedh konfigurimin me F1-macro ne CV dhe vlereson vetem nje here ne Test."""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 2, 3, 4, 5, 6],
        "min_samples_leaf": [1, 2, 4],
        "class_weight": [None, "balanced"],
    }

    search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )

    print("\n========== DECISION TREE: PERZGJEDHJA E PARAMETRAVE ==========")
    print("Metoda: Stratified 5-Fold CV | Metrika: F1-macro")
    search.fit(X_train, y_train)

    model = search.best_estimator_
    model.cv_best_f1_macro_ = float(search.best_score_)
    model.cv_best_params_ = dict(search.best_params_)
    # Ruaj rezultatet e plota te kerkimit per transparence dhe raportim.
    model.cv_results_ = search.cv_results_

    predictions = model.predict(X_test)

    print("\nParametrat me te mire:")
    print(search.best_params_)
    print(f"F1-macro mesatar ne CV: {search.best_score_:.4f}")
    print("\n========== DECISION TREE: REZULTATET NE TEST ==========")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(
        f"F1-macro: "
        f"{f1_score(y_test, predictions, average='macro', zero_division=0):.4f}"
    )
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["B", "M"],
        target_names=["Beninj (B)", "Malinj (M)"],
        zero_division=0,
    ))
    print("\nConfusion Matrix (renditja B, M):")
    print(confusion_matrix(y_test, predictions, labels=["B", "M"]))

    return model, predictions


def visualize_decision_tree(model, feature_names, output_path=None, show=False):
    """Ruajtja e pemes se trajnuar; shfaqja interaktive eshte opsionale."""
    fig, ax = plt.subplots(figsize=(24, 12))
    plot_tree(
        model,
        feature_names=list(feature_names),
        class_names=["Benign", "Malignant"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Decision Tree - Breast Cancer Classification")

    if output_path is not None:
        fig.savefig(output_path, dpi=250, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
