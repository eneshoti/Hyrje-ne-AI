"""K-Nearest Neighbors (KNN) me perzgjedhje te K permes Stratified 5-Fold CV."""

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def run_knn(X_train, X_test, y_train, y_test):
    """Zgjedh K vetem me train set, trajnon modelin final dhe vlereson test set."""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    k_values = range(1, 32, 2)
    cv_results = []

    print("\n========== KNN: PERZGJEDHJA AUTOMATIKE E K ==========")
    print("Metoda: Stratified 5-Fold Cross Validation | Metrika: F1-macro")

    for k in k_values:
        candidate = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=k)
        )
        scores = cross_val_score(
            candidate, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1
        )
        mean_score = float(scores.mean())
        cv_results.append((k, mean_score))
        print(f"k={k:2d} | F1-macro CV: {mean_score:.4f} "
              f"(+/- {scores.std():.4f})")

    # Ne rast barazimi, max() zgjedh vleren e pare te K ne rend rrites.
    best_k, best_cv_score = max(cv_results, key=lambda item: item[1])
    print(f"\nK i zgjedhur automatikisht: {best_k}")
    print(f"F1-macro mesatar ne CV: {best_cv_score:.4f}")

    # Modeli final trajnohet ne te gjithe train set; test set nuk perdoret per tuning.
    knn_model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=best_k)
    )
    knn_model.fit(X_train, y_train)
    knn_model.best_k_ = int(best_k)
    knn_model.cv_best_f1_macro_ = float(best_cv_score)
    y_pred = knn_model.predict(X_test)

    print("\n========== REZULTATET KNN NE TEST SET ==========")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, labels=["B", "M"],
        target_names=["Beninj (B)", "Malinj (M)"], zero_division=0
    ))
    print("Confusion Matrix (renditja B, M):")
    print(confusion_matrix(y_test, y_pred, labels=["B", "M"]))

    return knn_model, y_pred
