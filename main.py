
# Importimi i pandas per leximin dhe manipulimin e dataset-it
import pandas as pd

# Importimi i numpy per operacione numerike dhe pozicionimin e grafikave
import numpy as np

# Importimi i matplotlib per krijimin e grafikave
import matplotlib.pyplot as plt

# Importimi i seaborn per vizualizime statistikore
import seaborn as sns

# Importimi i train_test_split per ndarjen e dataset-it ne Train dhe Test
from sklearn.model_selection import train_test_split

# Importimi i metrikave per krahasimin e algoritmeve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Importimi i funksionit KNN nga folderi models
from models.knn import run_knn

# Importimi i funksionit OneR nga folderi models
from models.oner import train_one_r

# Importimi i funksionit Naive Bayes nga folderi models
from models.naive_bayes import train_naive_bayes
from models.random_forest import train_random_forest
from utils.results import save_results

from models.decision_tree import (
    train_decision_tree,
    visualize_decision_tree
)

# ==========================================
# 1. EMRAT E KOLONAVE
# ==========================================

# Percaktimi i emrave te kolonave sipas dataset-it Breast Cancer Wisconsin
columns = [
    "ID", "Diagnosis",
    "Radius_Mean", "Texture_Mean", "Perimeter_Mean",
    "Area_Mean", "Smoothness_Mean", "Compactness_Mean",
    "Concavity_Mean", "Concave_Points_Mean",
    "Symmetry_Mean", "Fractal_Dimension_Mean",
    "Radius_SE", "Texture_SE", "Perimeter_SE",
    "Area_SE", "Smoothness_SE", "Compactness_SE",
    "Concavity_SE", "Concave_Points_SE",
    "Symmetry_SE", "Fractal_Dimension_SE",
    "Radius_Worst", "Texture_Worst", "Perimeter_Worst",
    "Area_Worst", "Smoothness_Worst", "Compactness_Worst",
    "Concavity_Worst", "Concave_Points_Worst",
    "Symmetry_Worst", "Fractal_Dimension_Worst"
]


# ==========================================
# 2. LEXIMI I DATASET-IT
# ==========================================

# Leximi i dataset-it nga skedari wdbc.data
# header=None tregon se skedari nuk ka emra kolonash
# names=columns vendos emrat qe i kemi percaktuar me lart
data = pd.read_csv(
    "dataset/wdbc.data",
    header=None,
    names=columns
)

# Shfaqja e pese rreshtave te pare te dataset-it
print("\n--- MOSTRAT E PARA ---")
print(data.head())

# Shfaqja e numrit te mostrave dhe kolonave
print("\nNumri i mostrave:", data.shape[0])
print("Numri i kolonave:", data.shape[1])

# Shfaqja e numrit te rasteve beninje dhe malinje
print("\nShperndarja e diagnozave:")
print(data["Diagnosis"].value_counts())

# Kontrollimi nese dataset-i ka vlera qe mungojne
print("\nVlerat qe mungojne:")
print(data.isnull().sum().sum())

# Kontrollimi nese ka rreshta te perseritur
print("\nRreshtat e perseritur:")
print(data.duplicated().sum())


# ==========================================
# 3. ANALIZA STATISTIKORE
# ==========================================

# Llogaritja e statistikave pershkruese per karakteristikat numerike
# describe() jep mesataren, devijimin standard, minimumin dhe maksimumin
print("\n--- STATISTIKAT PERSHKRUESE ---")
print(data.iloc[:, 2:].describe().T)

# Llogaritja e mesatareve te karakteristikave sipas diagnozes
# numeric_only=True perdor vetem kolonat numerike
print("\n--- MESATARET SIPAS DIAGNOZES ---")
print(
    data.groupby("Diagnosis")
    .mean(numeric_only=True)
    .iloc[:, 1:]
    .T
)


# ==========================================
# 4. VIZUALIZIMI I TE DHENAVE
# ==========================================

# Krijimi i grafikut Boxplot per Radius_Mean sipas diagnozes
plt.figure(figsize=(8, 5))
sns.boxplot(data=data, x="Diagnosis", y="Radius_Mean")
plt.title("Radius Mean sipas diagnozes")
plt.show()

# Krijimi i grafikut Boxplot per Area_Mean sipas diagnozes
plt.figure(figsize=(8, 5))
sns.boxplot(data=data, x="Diagnosis", y="Area_Mean")
plt.title("Area Mean sipas diagnozes")
plt.show()

# Llogaritja e korrelacionit midis karakteristikave numerike
correlation = data.iloc[:, 2:].corr()

# Krijimi i hartes vizuale te korrelacionit
plt.figure(figsize=(16, 12))
sns.heatmap(correlation, cmap="coolwarm")
plt.title("Matrica e korrelacionit")
plt.show()


# ==========================================
# 5. NDARJA E TE DHENAVE TRAIN / TEST
# ==========================================

# Percaktimi i X si karakteristika hyrese te dataset-it
# ID dhe Diagnosis nuk perfshihen si karakteristika
X = data.drop(columns=["ID", "Diagnosis"])

# Percaktimi i y si kolona qe permban diagnozen
y = data["Diagnosis"]

# Ndarja e dataset-it ne 80% Train dhe 20% Test
# random_state=42 siguron ndarje te njejte ne ekzekutime
# stratify=y ruan perqindjen e klasave B dhe M ne te dy grupet
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Shfaqja e madhesise se grupeve Train dhe Test
print("\n--- NDARJA E DATASET-IT ---")
print("Train:", X_train.shape)
print("Test:", X_test.shape)


# ==========================================
# 6. ALGORITMI KNN
# ==========================================

# Ekzekutimi i algoritmit KNN nga skedari models/knn.py
# Funksioni kthen modelin e trajnuar dhe parashikimet
knn_model, knn_predictions = run_knn(
    X_train,
    X_test,
    y_train,
    y_test
)


# ==========================================
# 7. ALGORITMI ONER
# ==========================================

# Ekzekutimi i algoritmit OneR nga skedari models/oner.py
# Funksioni kthen modelin, karakteristiken me te mire dhe parashikimet
oner_model, best_feature, oner_predictions = train_one_r(
    X_train,
    X_test,
    y_train,
    y_test
)


# ==========================================
# 8. ALGORITMI NAIVE BAYES
# ==========================================

# Ekzekutimi i algoritmit Naive Bayes nga skedari models/naive_bayes.py
# Funksioni kthen modelin e trajnuar dhe parashikimet
nb_model, nb_predictions = train_naive_bayes(
    X_train,
    X_test,
    y_train,
    y_test
)

# ==========================================
# 9. ALGORITMI DECISION TREE
# ==========================================

# Ekzekutimi i Decision Tree nga skedari models/decision_tree.py
# Funksioni kthen modelin e trajnuar dhe parashikimet
dt_model, dt_predictions = train_decision_tree(
    X_train,
    X_test,
    y_train,
    y_test
)
# ==========================================
# VIZUALIZIMI I DECISION TREE
# ==========================================

# Paraqitja grafike e pemes se vendimeve
visualize_decision_tree(
    dt_model,
    X_train.columns
)


# ==========================================
# 10. ALGORITMI RANDOM FOREST
# ==========================================

# Ekzekutimi i Random Forest nga skedari models/random_forest.py
# Parametrat zgjidhen me 5-Fold CV vetem ne Train set.
rf_model, rf_predictions = train_random_forest(
    X_train,
    X_test,
    y_train,
    y_test
)


# ==========================================
# 11. KRAHASIMI I ACCURACY
# ==========================================

# Llogaritja e saktesise per secilin algoritëm
knn_accuracy = accuracy_score(y_test, knn_predictions)
oner_accuracy = accuracy_score(y_test, oner_predictions)
nb_accuracy = accuracy_score(y_test, nb_predictions)
dt_accuracy = accuracy_score(y_test, dt_predictions)
rf_accuracy = accuracy_score(y_test, rf_predictions)

# Emrat e algoritmeve
algorithms = ["KNN", "OneR", "Naive Bayes", "Decision Tree", "Random Forest"]

# Rezultatet e saktesise ne perqindje
accuracies = [
    knn_accuracy * 100,
    oner_accuracy * 100,
    nb_accuracy * 100,
    dt_accuracy * 100,
    rf_accuracy * 100
]

# Krijimi i grafikut te krahasimit
plt.figure(figsize=(9, 5))
bars = plt.bar(algorithms, accuracies)

# Vendosja e titullit dhe emrave te boshteve
plt.title("Krahasimi i Accuracy per pese algoritmet")
plt.xlabel("Algoritmet")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

# Shfaqja e perqindjes mbi secilen shtylle
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.show()


# ==========================================
# 11. CONFUSION MATRIX PER KNN
# ==========================================

# Llogaritja e matrices se konfuzionit per KNN
knn_cm = confusion_matrix(
    y_test,
    knn_predictions,
    labels=["B", "M"]
)

# Krijimi i grafikut te matrices se konfuzionit
plt.figure(figsize=(7, 5))

sns.heatmap(
    knn_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Beninj (B)", "Malinj (M)"],
    yticklabels=["Beninj (B)", "Malinj (M)"]
)

# Vendosja e titullit dhe emrave te boshteve
plt.title("Confusion Matrix - KNN")
plt.xlabel("Diagnoza e parashikuar")
plt.ylabel("Diagnoza reale")

plt.tight_layout()
plt.show()


# ==========================================
# 12. CONFUSION MATRIX PER ONER
# ==========================================

# Llogaritja e matrices se konfuzionit per OneR
oner_cm = confusion_matrix(
    y_test,
    oner_predictions,
    labels=["B", "M"]
)

# Krijimi i grafikut te matrices se konfuzionit
plt.figure(figsize=(7, 5))

sns.heatmap(
    oner_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Beninj (B)", "Malinj (M)"],
    yticklabels=["Beninj (B)", "Malinj (M)"]
)

# Vendosja e titullit dhe emrave te boshteve
plt.title("Confusion Matrix - OneR")
plt.xlabel("Diagnoza e parashikuar")
plt.ylabel("Diagnoza reale")

plt.tight_layout()
plt.show()


# ==========================================
# 13. CONFUSION MATRIX PER NAIVE BAYES
# ==========================================

# Llogaritja e matrices se konfuzionit per Naive Bayes
nb_cm = confusion_matrix(
    y_test,
    nb_predictions,
    labels=["B", "M"]
)

# Krijimi i grafikut te matrices se konfuzionit
plt.figure(figsize=(7, 5))

sns.heatmap(
    nb_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Beninj (B)", "Malinj (M)"],
    yticklabels=["Beninj (B)", "Malinj (M)"]
)

# Vendosja e titullit dhe emrave te boshteve
plt.title("Confusion Matrix - Naive Bayes")
plt.xlabel("Diagnoza e parashikuar")
plt.ylabel("Diagnoza reale")

plt.tight_layout()
plt.show()

# ==========================================
# CONFUSION MATRIX PER DECISION TREE
# ==========================================

# Llogaritja e matrices se konfuzionit per Decision Tree
dt_cm = confusion_matrix(
    y_test,
    dt_predictions,
    labels=["B", "M"]
)

# Krijimi i grafikut te matrices se konfuzionit
plt.figure(figsize=(7, 5))

sns.heatmap(
    dt_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Beninj (B)", "Malinj (M)"],
    yticklabels=["Beninj (B)", "Malinj (M)"]
)

plt.title("Confusion Matrix - Decision Tree")
plt.xlabel("Diagnoza e parashikuar")
plt.ylabel("Diagnoza reale")

plt.tight_layout()
plt.show()


# ==========================================
# 14. CONFUSION MATRIX PER RANDOM FOREST

# Llogaritja e matrices se konfuzionit per Random Forest
rf_cm = confusion_matrix(
    y_test,
    rf_predictions,
    labels=["B", "M"]
)

plt.figure(figsize=(7, 5))
sns.heatmap(
    rf_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Beninj (B)", "Malinj (M)"],
    yticklabels=["Beninj (B)", "Malinj (M)"]
)
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Diagnoza e parashikuar")
plt.ylabel("Diagnoza reale")
plt.tight_layout()
plt.show()


# ==========================================
# 15. KRAHASIMI I METRIKAVE PER TE DY KLASAT
# ==========================================

# Ruajtja e parashikimeve sipas algoritmit.
predictions_by_algorithm = {
    "KNN": knn_predictions,
    "OneR": oner_predictions,
    "Naive Bayes": nb_predictions,
    "Decision Tree": dt_predictions,
    "Random Forest": rf_predictions
}

# Llogaritja e metrikave veçmas per klasat B dhe M.
# Macro F1 trajton te dy klasat me peshe te barabarte.
metrics_by_algorithm = []

for algorithm_name, predictions in predictions_by_algorithm.items():
    metrics_by_algorithm.append({
        "Algoritmi": algorithm_name,
        "Accuracy (%)": accuracy_score(y_test, predictions) * 100,
        "Precision (B) (%)": precision_score(
            y_test, predictions, pos_label="B", zero_division=0
        ) * 100,
        "Recall (B) (%)": recall_score(
            y_test, predictions, pos_label="B", zero_division=0
        ) * 100,
        "F1-Score (B) (%)": f1_score(
            y_test, predictions, pos_label="B", zero_division=0
        ) * 100,
        "Precision (M) (%)": precision_score(
            y_test, predictions, pos_label="M", zero_division=0
        ) * 100,
        "Recall (M) (%)": recall_score(
            y_test, predictions, pos_label="M", zero_division=0
        ) * 100,
        "F1-Score (M) (%)": f1_score(
            y_test, predictions, pos_label="M", zero_division=0
        ) * 100,
        "Macro F1 (%)": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ) * 100
    })

# Ruajtja e metrikave te klases M per grafikun ekzistues.
precision_values = [
    row["Precision (M) (%)"] / 100 for row in metrics_by_algorithm
]
recall_values = [
    row["Recall (M) (%)"] / 100 for row in metrics_by_algorithm
]
f1_values = [
    row["F1-Score (M) (%)"] / 100 for row in metrics_by_algorithm
]

# Grafiku i metrikave per klasen malinje (M).
x_positions = np.arange(len(algorithms))
bar_width = 0.25

plt.figure(figsize=(10, 6))

bars_precision = plt.bar(
    x_positions - bar_width,
    precision_values,
    bar_width,
    label="Precision (M)"
)

bars_recall = plt.bar(
    x_positions,
    recall_values,
    bar_width,
    label="Recall (M)"
)

bars_f1 = plt.bar(
    x_positions + bar_width,
    f1_values,
    bar_width,
    label="F1-Score (M)"
)

plt.title("Krahasimi i metrikave per klasen malinje")
plt.xlabel("Algoritmet")
plt.ylabel("Rezultati")
plt.xticks(x_positions, algorithms)
plt.ylim(0, 1.1)
plt.legend()

for bars in [bars_precision, bars_recall, bars_f1]:
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f"{height:.2f}",
            ha="center",
            fontsize=8
        )

plt.tight_layout()
plt.show()


# ==========================================
# 16. VIZUALIZIMI I RREGULLAVE ONER
# ==========================================

# Marrja e intervaleve te karakteristikes me te mire
# duke perdorur discretizer-in e trajnuar nga OneR
best_train_bins = oner_model["discretizer"].transform(
    X_train[[best_feature]]
).astype(int).ravel()

# Numerimi i mostrave Train ne secilin interval
bin_counts = pd.Series(
    best_train_bins
).value_counts().sort_index()

# Krijimi i emrave per secilin interval
rule_labels = [
    f"Bin {bin_value} -> {oner_model['rules'][bin_value]}"
    for bin_value in bin_counts.index
]

# Krijimi i grafikut te rregullave OneR
plt.figure(figsize=(9, 5))

bars = plt.bar(
    rule_labels,
    bin_counts.values
)

# Vendosja e titullit dhe emrave te boshteve
plt.title(f"Rregullat OneR - Karakteristika: {best_feature}")
plt.xlabel("Intervalet dhe diagnozat e parashikuara")
plt.ylabel("Numri i mostrave ne Train")

# Rrotullimi i emrave per lexueshmeri
plt.xticks(rotation=30, ha="right")

# Shfaqja e numrit te mostrave mbi secilen shtylle
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        str(int(height)),
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()


# ==========================================
# 17. PERMBLEDHJA E REZULTATEVE
# ==========================================

# Tabela perfundimtare perfshin te dy klasat (B dhe M).
results = pd.DataFrame(metrics_by_algorithm)

# Renditja sipas Accuracy nga me i larti.
results = results.sort_values(
    by="Accuracy (%)",
    ascending=False
).round(2)

print("\n========== KRAHASIMI PERFUNDIMTAR ==========")
print(results.to_string(index=False))

# Identifikimi i algoritmit me Accuracy me te larte.
best_accuracy_algorithm = results.iloc[0]["Algoritmi"]

# Identifikimi i algoritmit me Macro F1 me te larte.
best_macro_f1_algorithm = results.sort_values(
    by="Macro F1 (%)",
    ascending=False
).iloc[0]["Algoritmi"]

# Identifikimi i algoritmit me Recall(M) me te larte.
best_malignant_recall_algorithm = results.sort_values(
    by="Recall (M) (%)",
    ascending=False
).iloc[0]["Algoritmi"]

print("\nAlgoritmi me Accuracy me te larte:", best_accuracy_algorithm)
print("Algoritmi me Macro F1 me te larte:", best_macro_f1_algorithm)
print(
    "Algoritmi me Recall(M) me te larte:",
    best_malignant_recall_algorithm
)


# ==========================================
# 18. RUAJTJA AUTOMATIKE E REZULTATEVE
# ==========================================

# ID-te merren nga indekset origjinale te mostrave ne Test set.
test_ids = data.loc[X_test.index, "ID"]

# Te gjitha parashikimet dergohen ne funksionin e ruajtjes.
predictions_by_algorithm = {
    "KNN": knn_predictions,
    "OneR": oner_predictions,
    "Naive Bayes": nb_predictions,
    "Decision Tree": dt_predictions,
    "Random Forest": rf_predictions
}

save_results(
    results=results,
    y_test=y_test,
    predictions_by_algorithm=predictions_by_algorithm,
    test_ids=test_ids,
    random_forest_model=rf_model,
    feature_names=X_train.columns
)
