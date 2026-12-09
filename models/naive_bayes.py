
# Importimi i algoritmit Gaussian Naive Bayes
from sklearn.naive_bayes import GaussianNB

# Importimi i metrikave per vleresimin e modelit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Funksioni qe ekzekuton algoritmin Naive Bayes
# Merr si parametra te dhenat Train dhe Test
def train_naive_bayes(X_train, X_test, y_train, y_test):

    # Krijimi i modelit Gaussian Naive Bayes
    nb_model = GaussianNB()

    # Trajnimi i modelit me te dhenat Train
    nb_model.fit(X_train, y_train)

    # Parashikimi i diagnozave per te dhenat Test
    test_predictions = nb_model.predict(X_test)

    # Llogaritja e saktesise ne te dhenat Test
    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    # Shfaqja e rezultateve
    print("\n========== NAIVE BAYES RESULTS ==========")

    print(
        "Testing Accuracy:",
        round(test_accuracy * 100, 2),
        "%"
    )

    # Shfaqja e matrices se konfuzionit ne renditjen B, M
    print("\nConfusion Matrix (B, M):")

    print(
        confusion_matrix(
            y_test,
            test_predictions,
            labels=["B", "M"]
        )
    )

    # Shfaqja e Precision, Recall dhe F1-score
    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            labels=["B", "M"],
            zero_division=0
        )
    )

    # Kthimi i modelit te trajnuar dhe parashikimeve
    return nb_model, test_predictions
