
# Importimi i pandas per leximin dhe manipulimin e dataset-it
import pandas as pd

# Importimi i numpy per operacione numerike
import numpy as np

# Importimi i matplotlib per krijimin e grafikave
import matplotlib.pyplot as plt

# Importimi i seaborn per vizualizime statistikore
import seaborn as sns

# Importimi i train_test_split per ndarjen e dataset-it ne Train dhe Test
from sklearn.model_selection import train_test_split

# Importimi i KBinsDiscretizer per ndarjen e vlerave numerike ne intervale
from sklearn.preprocessing import KBinsDiscretizer

# Importimi i metrikave per vleresimin e algoritmit OneR
from sklearn.metrics import (
    accuracy_score,          # Matja e saktesise se modelit
    classification_report,   # Precision, Recall dhe F1-score
    confusion_matrix         # Matrica e konfuzionit
)

# Importimi i funksionit KNN nga folderi models
from models.knn import run_knn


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

# Percaktimi i X si karakteristika hyrëse te dataset-it
# ID dhe Diagnosis nuk perfshihen si karakteristika
X = data.drop(columns=["ID", "Diagnosis"])

# Percaktimi i y si kolona qe permban diagnozen
y = data["Diagnosis"]

# Ndarja e dataset-it ne 80% Train dhe 20% Test
# random_state=42 siguron qe ndarja te jete e njejte ne ekzekutime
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
# I dergojme te dhenat Train dhe Test si parametra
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

# Shfaqja e titullit per algoritmin OneR
print("\n--- ALGORITMI ONER ---")

# Variablat ku do te ruhen karakteristika dhe rregullat me te mira
best_feature = None
best_discretizer = None
best_rules = None

# Fillimisht saktesia me e mire vendoset ne -1
best_train_accuracy = -1

# Testimi i seciles karakteristike te dataset-it
for feature in X_train.columns:

    # Krijimi i ndarjes ne 5 intervale sipas kuantileve
    # strategy="quantile" krijon intervale bazuar ne shperndarjen e vlerave
    discretizer = KBinsDiscretizer(
        n_bins=5,
        encode="ordinal",
        strategy="quantile"
    )

    # Trajnimi i discretizer vetem me te dhenat Train
    # fit_transform i ndan vlerat ne intervale numerike
    train_bins = discretizer.fit_transform(
        X_train[[feature]]
    ).astype(int).ravel()

    # Krijimi i fjalorit ku do te ruhen rregullat e OneR
    rules = {}

    # Kalimi neper secilin interval qe ekziston ne Train
    for bin_value in np.unique(train_bins):

        # Marrja e diagnozave qe i perkasin intervalit aktual
        labels = y_train.iloc[
            np.where(train_bins == bin_value)[0]
        ]

        # Gjetja e diagnozes qe paraqitet me shpesh ne interval
        # Kjo diagnoze behet rregulli per ate interval
        rules[bin_value] = labels.mode()[0]

    # Krijimi i parashikimeve per te dhenat Train
    # Secilit interval i caktohet diagnoza sipas rregullit te krijuar
    train_predictions = [
        rules[bin_value] for bin_value in train_bins
    ]

    # Llogaritja e saktesise se karakteristikes aktuale ne Train
    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    # Kontrollimi nese kjo karakteristike ka saktesi me te larte
    if train_accuracy > best_train_accuracy:

        # Ruajtja e saktesise me te mire
        best_train_accuracy = train_accuracy

        # Ruajtja e emrit te karakteristikes me te mire
        best_feature = feature

        # Ruajtja e discretizer te trajnuar
        best_discretizer = discretizer

        # Ruajtja e rregullave te krijuara
        best_rules = rules


# ==========================================
# 8. TESTIMI I ALGORITMIT ONER
# ==========================================

# Transformimi i karakteristikes me te mire ne intervale per Test
# Perdoret discretizer i trajnuar me te dhenat Train
test_bins = best_discretizer.transform(
    X_test[[best_feature]]
).astype(int).ravel()

# Gjetja e diagnozes qe paraqitet me shpesh ne te dhenat Train
# Perdoret si parashikim rezervë per intervale pa rregull
default_class = y_train.mode()[0]

# Parashikimi i diagnozave per secilin interval te Test
# Nese intervali nuk gjendet ne rregulla, perdoret default_class
oner_predictions = [
    best_rules.get(bin_value, default_class)
    for bin_value in test_bins
]


# ==========================================
# 9. REZULTATET E ONER
# ==========================================

# Shfaqja e karakteristikes qe OneR e ka zgjedhur si me te mire
print("\nKarakteristika e zgjedhur:", best_feature)

# Shfaqja e saktesise se karakteristikes ne te dhenat Train
print("Accuracy ne Train:", best_train_accuracy)

# Shfaqja e rregullave te krijuara nga OneR
print("\nRregullat OneR:")
for bin_value, diagnosis in best_rules.items():
    print(f"Bin {bin_value} -> {diagnosis}")

# Shfaqja e rezultateve te testimit
print("\n--- REZULTATET ONER ---")

# Llogaritja e saktesise ne te dhenat Test
print(
    "Accuracy:",
    accuracy_score(y_test, oner_predictions)
)

# Shfaqja e Precision, Recall dhe F1-score per klasat B dhe M
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        oner_predictions,
        labels=["B", "M"]
    )
)

# Shfaqja e matrices se konfuzionit
# Rreshtat dhe kolonat jane ne renditjen B pastaj M
print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        oner_predictions,
        labels=["B", "M"]
    )
)
