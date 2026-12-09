
# Importimi i StratifiedKFold per ndarjen e te dhenave ne 5 pjese
# dhe cross_val_score per vleresimin e modelit
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Importimi i StandardScaler per standardizimin e te dhenave
from sklearn.preprocessing import StandardScaler

# Importimi i algoritmit K-Nearest Neighbors
from sklearn.neighbors import KNeighborsClassifier

# Importimi i make_pipeline per kombinimin e standardizimit me algoritmin KNN
from sklearn.pipeline import make_pipeline

# Importimi i metrikave per vleresimin e rezultateve
from sklearn.metrics import (
    accuracy_score,          # Matja e saktesise se modelit
    classification_report,   # Precision, Recall dhe F1-score
    confusion_matrix         # Matrica e konfuzionit
)


# Funksioni qe ekzekuton algoritmin KNN
# Merr si parametra te dhenat Train dhe Test
def run_knn(X_train, X_test, y_train, y_test):

    # Krijimi i validimit me 5 ndarje
    # shuffle=True per perzierjen e te dhenave
    # random_state=42 per rezultate te riprodhueshme
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Shfaqja e titullit te testimit
    print("\n--- TESTIMI I VLERAVE K PER KNN ---")

    # Testimi i vlerave tek te k nga 1 deri ne 31
    for k in range(1, 32, 2):

        # Krijimi i modelit me standardizim dhe KNN
        model = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=k)
        )

        # Vleresimi i modelit duke perdorur validimin me 5 ndarje
        # scoring="f1_macro" llogarit F1-score mesatar per te dy klasat
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro"
        )

        # Shfaqja e rezultatit mesatar per secilen vlere te k
        print(f"k={k}, F1-macro mesatar: {scores.mean():.4f}")

    # Krijimi i modelit final KNN me k=3
    knn_model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=3)
    )

    # Trajnimi i modelit me te dhenat Train
    knn_model.fit(X_train, y_train)

    # Parashikimi i diagnozave per te dhenat Test
    y_pred = knn_model.predict(X_test)

    # Shfaqja e rezultateve perfundimtare
    print("\n--- REZULTATET KNN ---")

    # Llogaritja e saktesise se modelit
    print("Accuracy:", accuracy_score(y_test, y_pred))

    # Shfaqja e Precision, Recall, F1-score dhe metrikave te tjera
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Shfaqja e matricës se konfuzionit
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Kthimi i modelit te trajnuar dhe parashikimeve ne main.py
    return knn_model, y_pred
