import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def train_decision_tree(X_train, X_test, y_train, y_test):

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        random_state=42
    )

    # Trajnimi i modelit me Train set
    model.fit(X_train, y_train)

    # Parashikimi ne Test set
    y_pred = model.predict(X_test)

    print("\n========== DECISION TREE RESULTS ==========")

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=["B", "M"],
        target_names=["Beninj (B)", "Malinj (M)"],
        zero_division=0
    ))

    print("\nConfusion Matrix (renditja B, M):")
    print(confusion_matrix(y_test, y_pred, labels=["B", "M"]))

    return model, y_pred

def visualize_decision_tree(model, feature_names):
    plt.figure(figsize=(24, 12))

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["Benign", "Malignant"],
        filled=True,
        rounded=True,
        fontsize=8
    )

    plt.title("Decision Tree - Breast Cancer Classification")
    plt.show()