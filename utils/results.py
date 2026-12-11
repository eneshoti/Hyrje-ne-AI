"""Ruajtja automatike e rezultateve te eksperimenteve ne folderin results/."""

from pathlib import Path
from datetime import datetime
import shutil

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


def save_results(results, y_test, predictions_by_algorithm, test_ids,
                 random_forest_model, feature_names):
    """Ruaj metrikat, confusion matrices, rendesine e karakteristikave dhe gabimet."""

    output_dir = Path("results")
    confusion_dir = output_dir / "confusion_matrices"
    confusion_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tabela e krahasimit te algoritmeve.
    results.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")

    # 2. Nje confusion matrix per secilin algoritëm.
    for algorithm_name, predictions in predictions_by_algorithm.items():
        matrix = confusion_matrix(y_test, predictions, labels=["B", "M"])

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Beninj (B)", "Malinj (M)"],
            yticklabels=["Beninj (B)", "Malinj (M)"]
        )
        plt.title(f"Confusion Matrix - {algorithm_name}")
        plt.xlabel("Diagnoza e parashikuar")
        plt.ylabel("Diagnoza reale")
        plt.tight_layout()

        filename = algorithm_name.lower().replace(" ", "_") + ".png"
        plt.savefig(confusion_dir / filename, dpi=300, bbox_inches="tight")
        plt.close()

    # 3. Grafiku i 15 karakteristikave me te rendesishme te Random Forest.
    importance_df = pd.DataFrame({
        "Karakteristika": list(feature_names),
        "Rendesia": random_forest_model.feature_importances_
    }).sort_values("Rendesia", ascending=False).head(15)

    importance_df = importance_df.sort_values("Rendesia", ascending=True)

    plt.figure(figsize=(10, 7))
    plt.barh(importance_df["Karakteristika"], importance_df["Rendesia"])
    plt.title("15 karakteristikat me te rendesishme - Random Forest")
    plt.xlabel("Rendesia e karakteristikes")
    plt.ylabel("Karakteristika")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Ruajtja e mostrave ku te pakten nje algoritëm ka gabuar.
    errors_df = pd.DataFrame({
        "ID": list(test_ids),
        "Diagnoza_reale": list(y_test)
    })

    error_columns = []

    for algorithm_name, predictions in predictions_by_algorithm.items():
        prediction_column = algorithm_name.replace(" ", "_") + "_parashikimi"
        error_column = algorithm_name.replace(" ", "_") + "_gabim"

        errors_df[prediction_column] = list(predictions)
        errors_df[error_column] = (
            errors_df["Diagnoza_reale"] != errors_df[prediction_column]
        )
        error_columns.append(error_column)

    errors_df["Algoritmet_qe_gabuan"] = errors_df.apply(
        lambda row: ", ".join(
            algorithm_name
            for algorithm_name, error_column in zip(
                predictions_by_algorithm.keys(), error_columns
            )
            if row[error_column]
        ),
        axis=1
    )

    misclassified_df = errors_df[errors_df[error_columns].any(axis=1)].copy()
    misclassified_df.to_csv(
        output_dir / "misclassified_samples.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 5. Arkivimi i ketij ekzekutimi pa humbur rezultatet e meparshme.
    # Skedaret ne results/ mbeten gjithmone versioni me i fundit.
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    history_dir = output_dir / "history" / f"run_{timestamp}"
    history_confusion_dir = history_dir / "confusion_matrices"
    history_confusion_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(output_dir / "metrics.csv", history_dir / "metrics.csv")
    shutil.copy2(output_dir / "feature_importance.png", history_dir / "feature_importance.png")
    shutil.copy2(output_dir / "misclassified_samples.csv", history_dir / "misclassified_samples.csv")

    for image_path in confusion_dir.glob("*.png"):
        shutil.copy2(image_path, history_confusion_dir / image_path.name)

    print("\n========== REZULTATET U RUAJTEN ==========")
    print(f"Rezultatet e fundit: {output_dir.resolve()}")
    print(f"Arkivi i ketij ekzekutimi: {history_dir.resolve()}")
    print(f"Mostra me te pakten nje gabim: {len(misclassified_df)}")
    print("U ruajten metrikat, 5 confusion matrices, feature importance dhe gabimet.")
