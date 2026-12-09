import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
# Emrat e kolonave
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

# Leximi i dataset-it
data = pd.read_csv("dataset/wdbc.data", header=None, names=columns)

# Shfaqja e emrave të kolonave
print(data.head())

# Informacionet bazë për dataset-in
print("\nNumri i mostrave:", data.shape[0])
print("Numri i kolonave:", data.shape[1])

# Numri i mostrave sipas diagnozës
print("\nShperndarja e diagnozave:")
print(data["Diagnosis"].value_counts())

# Kontrollimi i vlerave qe mungojne
print("\nVlerat qe mungojne:")
print(data.isnull().sum().sum())

# Kontrollimi i rreshtave te perseritur
print("\nRreshtat e perseritur:")
print(data.duplicated().sum())

# Statistikat pershkruese te karakteristikave
print("\nStatistikat pershkruese:")
print(data.iloc[:, 2:].describe().T)

# Krahasimi i mesatareve sipas diagnozes
print("\nMesataret sipas diagnozes:")
print(data.groupby("Diagnosis").mean(numeric_only=True).iloc[:, 1:].T)

# Krahasimi i Radius_Mean sipas diagnozes
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="Diagnosis",
    y="Radius_Mean"
)

plt.title("Krahasimi i Radius_Mean sipas diagnozes")
plt.xlabel("Diagnoza")
plt.ylabel("Radius Mean")

plt.show()

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="Diagnosis",
    y="Area_Mean"
)

plt.title("Krahasimi i Area_Mean sipas diagnozes")
plt.xlabel("Diagnoza")
plt.ylabel("Area Mean")

plt.show()

# Analiza e korrelacionit mes karakteristikave

correlation = data.iloc[:, 2:].corr()

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False
)

plt.title("Korrelacioni mes karakteristikave")
plt.show()

# Ndarja e karakteristikave dhe target-it

X = data.drop(columns=["ID", "Diagnosis"])
y = data["Diagnosis"]

print("\nDimensionet e X:", X.shape)
print("Dimensionet e y:", y.shape)


# Ndarja e dataset-it ne 80% trajnim dhe 20% testim

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nMostrat per trajnim:", X_train.shape[0])
print("Mostrat per testim:", X_test.shape[0])

# Normalizimi i karakteristikave

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nDimensionet pas normalizimit:")
print("X_train:", X_train_scaled.shape)
print("X_test:", X_test_scaled.shape)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for k in range(1, 32, 2):
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro"
    )

    print(f"k={k}, F1-macro mesatar: {scores.mean():.4f}")

    # Krijimi i modelit kNN me k=3

knn_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)

# Trajnimi i modelit
knn_model.fit(X_train, y_train)

# Parashikimi ne te dhenat e testimit
y_pred = knn_model.predict(X_test)

# Vleresimi i modelit
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))