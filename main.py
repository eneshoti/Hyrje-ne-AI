"""Eksperimentet kryesore per klasifikimin Breast Cancer Wisconsin."""

from pathlib import Path
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from models.knn import run_knn
from models.oner import train_one_r
from models.naive_bayes import train_naive_bayes
from models.decision_tree import train_decision_tree, visualize_decision_tree
from models.random_forest import train_random_forest
from utils.results import save_results

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset" / "wdbc.data"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 42
COLUMNS = [
    "ID", "Diagnosis", "Radius_Mean", "Texture_Mean", "Perimeter_Mean",
    "Area_Mean", "Smoothness_Mean", "Compactness_Mean", "Concavity_Mean",
    "Concave_Points_Mean", "Symmetry_Mean", "Fractal_Dimension_Mean",
    "Radius_SE", "Texture_SE", "Perimeter_SE", "Area_SE", "Smoothness_SE",
    "Compactness_SE", "Concavity_SE", "Concave_Points_SE", "Symmetry_SE",
    "Fractal_Dimension_SE", "Radius_Worst", "Texture_Worst",
    "Perimeter_Worst", "Area_Worst", "Smoothness_Worst",
    "Compactness_Worst", "Concavity_Worst", "Concave_Points_Worst",
    "Symmetry_Worst", "Fractal_Dimension_Worst",
]


def load_dataset():
    """Lexon dhe kontrollon strukturen baze te dataset-it."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Nuk u gjet dataset-i: {DATASET_PATH}")
    data = pd.read_csv(DATASET_PATH, header=None, names=COLUMNS)
    if data.shape != (569, 32):
        raise ValueError(f"Struktura e dataset-it nuk eshte 569x32; u gjet {data.shape}.")
    if data.isnull().any().any():
        raise ValueError("Dataset-i permban vlera qe mungojne.")
    if set(data["Diagnosis"].unique()) != {"B", "M"}:
        raise ValueError("Dataset-i duhet te permbaje te dy klasat B dhe M.")
    feature_columns = [column for column in COLUMNS if column not in {"ID", "Diagnosis"}]
    try:
        data[feature_columns] = data[feature_columns].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Te gjitha 30 karakteristikat duhet te jene numerike.") from exc
    if not np.isfinite(data[feature_columns].to_numpy(dtype=float)).all():
        raise ValueError("Karakteristikat permbajne NaN ose vlera infinite.")
    expected_counts = {"B": 357, "M": 212}
    actual_counts = data["Diagnosis"].value_counts().to_dict()
    if actual_counts != expected_counts:
        raise ValueError(
            f"Shperndarja e klasave nuk perputhet me dataset-in origjinal: "
            f"{actual_counts}; pritej {expected_counts}."
        )
    if data["ID"].duplicated().any():
        raise ValueError("U gjeten ID te perseritura ne dataset.")
    return data


def analyze_dataset(data):
    """Ruaj statistikat dhe vizualizimet eksploruese ne results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    features = data.drop(columns=["ID", "Diagnosis"])
    features.describe().T.to_csv(RESULTS_DIR / "descriptive_statistics.csv", encoding="utf-8-sig")
    data.groupby("Diagnosis")[features.columns].mean().T.to_csv(
        RESULTS_DIR / "class_means.csv", encoding="utf-8-sig"
    )
    data.groupby("Diagnosis")[features.columns].agg(
        ["mean", "median", "std"]
    ).to_csv(RESULTS_DIR / "class_descriptive_statistics.csv", encoding="utf-8-sig")

    counts = data["Diagnosis"].value_counts().reindex(["B", "M"])
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["Beninj (B)", "Malinj (M)"], counts.values)
    ax.set(title="Shperndarja e diagnozave", ylabel="Numri i mostrave")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "diagnosis_distribution.png", dpi=220)
    plt.close(fig)

    for feature, filename, title in [
        ("Radius_Mean", "radius_mean_by_diagnosis.png", "Radius Mean sipas diagnozes"),
        ("Area_Mean", "area_mean_by_diagnosis.png", "Area Mean sipas diagnozes"),
        ("Concave_Points_Mean", "concave_points_mean_by_diagnosis.png", "Concave Points Mean sipas diagnozes"),
        ("Perimeter_Worst", "perimeter_worst_by_diagnosis.png", "Perimeter Worst sipas diagnozes"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.boxplot(data=data, x="Diagnosis", y=feature, order=["B", "M"], ax=ax)
        ax.set(title=title, xlabel="Diagnoza", ylabel=feature)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / filename, dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(16, 12))
    sns.heatmap(features.corr(), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Matrica e korrelacionit te 30 karakteristikave")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "correlation_matrix.png", dpi=220)
    plt.close(fig)

    print("\n========== ANALIZA E DATASET-IT ==========")
    print(f"Mostra: {len(data)} | Karakteristika: {features.shape[1]}")
    print(f"Beninje: {(data['Diagnosis'] == 'B').sum()} | Malinje: {(data['Diagnosis'] == 'M').sum()}")
    print(f"Vlera qe mungojne: {int(data.isnull().sum().sum())}")
    print(f"Rreshta te perseritur: {int(data.duplicated().sum())}")


def build_metrics(y_test, predictions_by_algorithm, models):
    """Llogarit metrikat per te dy klasat dhe gabimet e rendesishme."""
    rows = []
    for name, predicted in predictions_by_algorithm.items():
        matrix = confusion_matrix(y_test, predicted, labels=["B", "M"])
        model = models[name]
        cv_score = getattr(model, "cv_best_f1_macro_", np.nan)
        if isinstance(model, dict):
            cv_score = model.get("cv_f1_macro", np.nan)
        rows.append({
            "Algoritmi": name,
            "Accuracy (%)": accuracy_score(y_test, predicted) * 100,
            "Precision (B) (%)": precision_score(y_test, predicted, pos_label="B", zero_division=0) * 100,
            "Recall (B) (%)": recall_score(y_test, predicted, pos_label="B", zero_division=0) * 100,
            "F1-Score (B) (%)": f1_score(y_test, predicted, pos_label="B", zero_division=0) * 100,
            "Precision (M) (%)": precision_score(y_test, predicted, pos_label="M", zero_division=0) * 100,
            "Recall (M) (%)": recall_score(y_test, predicted, pos_label="M", zero_division=0) * 100,
            "F1-Score (M) (%)": f1_score(y_test, predicted, pos_label="M", zero_division=0) * 100,
            "Macro F1 (%)": f1_score(y_test, predicted, average="macro", zero_division=0) * 100,
            "False Positives": int(matrix[0, 1]),
            "False Negatives": int(matrix[1, 0]),
            "CV F1-macro (%)": float(cv_score) * 100 if pd.notna(cv_score) else np.nan,
        })
    return pd.DataFrame(rows).sort_values("Macro F1 (%)", ascending=False).round(2)


def plot_model_comparisons(results):
    """Krijon grafik krahasues per performancen e modeleve."""
    charts = [
        (["Accuracy (%)"], "Krahasimi i Accuracy", "Accuracy (%)", "accuracy_comparison.png"),
        (["Recall (M) (%)", "Precision (M) (%)", "F1-Score (M) (%)"],
         "Metrikat per klasen malinje (M)", "Rezultati (%)", "malignant_metrics.png"),
        (["Macro F1 (%)"], "Krahasimi i Macro F1", "Macro F1 (%)", "macro_f1_comparison.png"),
    ]
    for columns, title, ylabel, filename in charts:
        ax = results.set_index("Algoritmi")[columns].plot(kind="bar", figsize=(10, 6), rot=15)
        ax.set(title=title, xlabel="Algoritmi", ylabel=ylabel)
        ax.set_ylim(0, 105)
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0.25)
        ax.figure.tight_layout()
        ax.figure.savefig(RESULTS_DIR / filename, dpi=220)
        plt.close(ax.figure)


def plot_one_r_rules(model, feature, X_train):
    """Vizualizon numrin e mostrave dhe klasen e mesuar per cdo interval OneR."""
    bins = model["discretizer"].transform(X_train[[feature]]).astype(int).ravel()
    counts = pd.Series(bins).value_counts().sort_index()
    edges = model["discretizer"].bin_edges_[0]
    labels = []
    for bin_number in counts.index:
        lower, upper = edges[int(bin_number)], edges[int(bin_number) + 1]
        closing = "]" if int(bin_number) == len(edges) - 2 else ")"
        predicted = model["rules"].get(int(bin_number), model["default_class"])
        class_label = "Beninj (B)" if predicted == "B" else "Malinj (M)"
        labels.append(f"[{lower:.3f}, {upper:.3f}{closing} → {class_label}")
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, counts.values)
    ax.set(title=f"Rregullat OneR – {feature}", xlabel="Intervali dhe klasa", ylabel="Mostra ne Train")
    ax.tick_params(axis="x", rotation=25)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "oner_rules.png", dpi=220)
    plt.close(fig)


def main():
    data = load_dataset()
    analyze_dataset(data)
    X = data.drop(columns=["ID", "Diagnosis"])
    y = data["Diagnosis"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")

    metadata = {
        "project": "Breast Cancer Wisconsin (Diagnostic)",
        "dataset_source": "UCI Machine Learning Repository",
        "dataset_doi": "10.24432/C5DW2B",
        "samples": int(len(data)),
        "features": int(X.shape[1]),
        "class_distribution": {
            str(label): int(count)
            for label, count in data["Diagnosis"].value_counts().sort_index().items()
        },
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_size": 0.2,
        "random_state": RANDOM_STATE,
        "cross_validation": "StratifiedKFold, 5 folds, shuffle=True, random_state=42",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "experiment_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    models, predictions = {}, {}
    models["KNN"], predictions["KNN"] = run_knn(X_train, X_test, y_train, y_test)
    models["OneR"], best_feature, predictions["OneR"] = train_one_r(X_train, X_test, y_train, y_test)
    oner_model = models["OneR"]
    oner_comparison = pd.DataFrame([
        {
            "CV_Selection_Criterion": "F1-macro",
            "Feature": best_feature,
            "CV_F1_Macro_Mean (%)": oner_model["cv_f1_macro"] * 100,
            "CV_F1_Macro_Std (pp)": oner_model["cv_f1_macro_std"] * 100,
            "CV_Recall_B_Mean (%)": oner_model["cv_recall_b"] * 100,
            "CV_Recall_B_Std (pp)": oner_model["cv_recall_b_std"] * 100,
            "CV_Recall_M_Mean (%)": oner_model["cv_recall_m"] * 100,
            "CV_Recall_M_Std (pp)": oner_model["cv_recall_m_std"] * 100,
            "Test_Accuracy (%)": accuracy_score(y_test, predictions["OneR"]) * 100,
            "Test_Recall_M (%)": recall_score(y_test, predictions["OneR"], pos_label="M", zero_division=0) * 100,
            "Test_False_Positive": oner_model["test_false_positives"],
            "Test_False_Negative": oner_model["test_false_negatives"],
        },
        {
            "CV_Selection_Criterion": "Recall(M)",
            "Feature": oner_model["recall_selected_feature"],
            "CV_F1_Macro_Mean (%)": oner_model["recall_selected_cv_f1_macro"] * 100,
            "CV_F1_Macro_Std (pp)": oner_model["recall_selected_cv_f1_macro_std"] * 100,
            "CV_Recall_B_Mean (%)": oner_model["recall_selected_cv_recall_b"] * 100,
            "CV_Recall_B_Std (pp)": oner_model["recall_selected_cv_recall_b_std"] * 100,
            "CV_Recall_M_Mean (%)": oner_model["recall_selected_cv_recall_m"] * 100,
            "CV_Recall_M_Std (pp)": oner_model["recall_selected_cv_recall_m_std"] * 100,
            "Test_Accuracy (%)": oner_model["recall_selected_test_accuracy"] * 100,
            "Test_Recall_M (%)": oner_model["recall_selected_test_recall_m"] * 100,
            "Test_False_Positive": oner_model["recall_selected_test_false_positives"],
            "Test_False_Negative": oner_model["recall_selected_test_false_negatives"],
        },
    ])
    oner_comparison.to_csv(RESULTS_DIR / "oner_selection_comparison.csv", index=False, encoding="utf-8-sig")
    models["Naive Bayes"], predictions["Naive Bayes"] = train_naive_bayes(X_train, X_test, y_train, y_test)
    models["Decision Tree"], predictions["Decision Tree"] = train_decision_tree(X_train, X_test, y_train, y_test)
    visualize_decision_tree(models["Decision Tree"], X_train.columns,
                            output_path=RESULTS_DIR / "decision_tree.png")
    dt_cv = pd.DataFrame(models["Decision Tree"].cv_results_)
    cv_columns = [
        "rank_test_score", "mean_test_score", "std_test_score",
        "mean_fit_time", "params",
    ]
    dt_cv[cv_columns].sort_values("rank_test_score").to_csv(
        RESULTS_DIR / "decision_tree_cv_results.csv", index=False, encoding="utf-8-sig"
    )

    # Random Forest mbetet algoritmi shtese.
    models["Random Forest"], predictions["Random Forest"] = train_random_forest(
        X_train, X_test, y_train, y_test
    )

    results = build_metrics(y_test, predictions, models)
    print("\n========== KRAHASIMI PERFUNDIMTAR ==========")
    print(results.to_string(index=False))
    plot_model_comparisons(results)
    plot_one_r_rules(models["OneR"], best_feature, X_train)

    save_results(
        results=results,
        y_test=y_test,
        predictions_by_algorithm=predictions,
        test_ids=data.loc[X_test.index, "ID"],
        random_forest_model=models["Random Forest"],
        feature_names=X_train.columns,
        output_dir=RESULTS_DIR,
    )
    best = results.iloc[0]
    best_recall = results.sort_values("Recall (M) (%)", ascending=False).iloc[0]
    print(f"\nMacro F1 me i larte: {best['Algoritmi']} ({best['Macro F1 (%)']:.2f}%)")
    print(f"Recall(M) me i larte: {best_recall['Algoritmi']} ({best_recall['Recall (M) (%)']:.2f}%)")
    print("Projekt akademik, jo mjet per diagnoze mjekesore.")


if __name__ == "__main__":
    main()
