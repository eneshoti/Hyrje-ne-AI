"""Random Forest me perzgjedhje hiperparametrash permes Stratified 5-Fold CV."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def train_random_forest(X_train, X_test, y_train, y_test):
    """
    Perzgjedh hiperparametrat vetem ne Train set, trajnon modelin final
    dhe e vlereson nje here ne Test set.

    Kthen:
        best_model: Random Forest i trajnuar me parametrat me te mire
        test_predictions: parashikimet per X_test
    """

    # Stratified CV ruan raportin e klasave B dhe M ne secilin fold.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Grid i kufizuar per te krahasuar kompleksitete te ndryshme te pyllit.
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "class_weight": [None, "balanced"],
    }

    base_model = RandomForestClassifier(
        random_state=42,
        # Paralelizimi menaxhohet nga GridSearchCV, jo edhe nga cdo pyll.
        n_jobs=1
    )

    search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0
    )

    print("\n========== RANDOM FOREST: PERZGJEDHJA E PARAMETRAVE ==========")
    print("Metoda: Stratified 5-Fold Cross Validation | Metrika: F1-macro")
    print("Grid Search po teston kombinimet e hiperparametrave...")

    # GridSearchCV perdor vetem X_train dhe y_train.
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_cv_score = float(search.best_score_)
    best_model.cv_best_f1_macro_ = best_cv_score
    best_model.cv_best_params_ = dict(search.best_params_)

    print("\nParametrat me te mire:")
    print(search.best_params_)
    print(f"F1-macro mesatar ne CV: {best_cv_score:.4f}")

    # Test set perdoret vetem pas perfundimit te zgjedhjes se parametrave.
    test_predictions = best_model.predict(X_test)

    print("\n========== REZULTATET RANDOM FOREST NE TEST SET ==========")
    print(f"Accuracy: {accuracy_score(y_test, test_predictions):.4f}")
    print(
        f"F1-macro: "
        f"{f1_score(y_test, test_predictions, average='macro', zero_division=0):.4f}"
    )
    print("\nConfusion Matrix (renditja B, M):")
    print(confusion_matrix(y_test, test_predictions, labels=["B", "M"]))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        test_predictions,
        labels=["B", "M"],
        target_names=["Beninj (B)", "Malinj (M)"],
        zero_division=0
    ))

    # Renditja e 10 karakteristikave me rendesine me te larte.
    importances = best_model.feature_importances_
    feature_importance = sorted(
        zip(X_train.columns, importances),
        key=lambda item: item[1],
        reverse=True
    )

    print("\n10 karakteristikat me te rendesishme:")
    for feature, importance in feature_importance[:10]:
        print(f"{feature}: {importance:.4f}")

    return best_model, test_predictions
