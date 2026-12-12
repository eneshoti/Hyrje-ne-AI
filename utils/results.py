"""Ruajtja e metrikave, grafikëve dhe analizës së gabimeve."""

from datetime import datetime
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


def save_results(
    results,
    y_test,
    predictions_by_algorithm,
    test_ids,
    random_forest_model=None,
    feature_names=None,
    output_dir=None,
):
    """Ruaj rezultatet aktuale dhe një kopje historike të çdo ekzekutimi."""
    output_dir = Path(output_dir) if output_dir else Path("results")
    confusion_dir = output_dir / "confusion_matrices"
    confusion_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")

    # Matricat kanë gjithmonë të njëjtin rend: B pastaj M.
    for name, predictions in predictions_by_algorithm.items():
        matrix = confusion_matrix(y_test, predictions, labels=["B", "M"])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Beninj (B)", "Malinj (M)"],
            yticklabels=["Beninj (B)", "Malinj (M)"], ax=ax,
        )
        ax.set(
            title=f"Confusion Matrix – {name}",
            xlabel="Diagnoza e parashikuar",
            ylabel="Diagnoza reale",
        )
        fig.tight_layout()
        filename = name.lower().replace(" ", "_") + ".png"
        fig.savefig(confusion_dir / filename, dpi=250, bbox_inches="tight")
        plt.close(fig)

    if random_forest_model is not None and feature_names is not None:
        importance = pd.DataFrame({
            "Karakteristika": list(feature_names),
            "Rëndësia": random_forest_model.feature_importances_,
        }).nlargest(15, "Rëndësia").sort_values("Rëndësia")
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(importance["Karakteristika"], importance["Rëndësia"])
        ax.set(title="15 karakteristikat më të rëndësishme – Random Forest",
               xlabel="Rëndësia", ylabel="Karakteristika")
        fig.tight_layout()
        fig.savefig(output_dir / "feature_importance.png", dpi=250,
                    bbox_inches="tight")
        plt.close(fig)
        importance.to_csv(output_dir / "feature_importance.csv",
                          index=False, encoding="utf-8-sig")

    errors = pd.DataFrame({
        "ID": list(test_ids),
        "Diagnoza_reale": list(y_test),
    })
    error_columns = []
    false_negative_frames = []

    for name, predictions in predictions_by_algorithm.items():
        safe_name = name.replace(" ", "_")
        prediction_column = f"{safe_name}_parashikimi"
        error_column = f"{safe_name}_gabim"
        errors[prediction_column] = list(predictions)
        errors[error_column] = errors["Diagnoza_reale"] != errors[prediction_column]
        error_columns.append(error_column)

        # False Negative: diagnoza reale M, por modeli parashikon B.
        fn_mask = (errors["Diagnoza_reale"] == "M") & (errors[prediction_column] == "B")
        if fn_mask.any():
            fn = errors.loc[fn_mask, ["ID", "Diagnoza_reale", prediction_column]].rename(
                columns={prediction_column: "Parashikimi"}
            )
            fn.insert(2, "Algoritmi", name)
            false_negative_frames.append(fn)
          
    errors["Numri_algoritmeve_qe_gabuan"] = errors[error_columns].sum(axis=1)
    errors["Algoritmet_qe_gabuan"] = errors.apply(
        lambda row: ", ".join(
            name for name, column in zip(predictions_by_algorithm, error_columns)
            if row[column]
        ),
        axis=1,
    )
    misclassified = errors.loc[errors[error_columns].any(axis=1)].copy()
    misclassified.to_csv(
        output_dir / "misclassified_samples.csv",
        index=False, encoding="utf-8-sig",
    )
    # Permbledh kombinimet e gabimeve: ndihmon te dallohen mostrat e veshtira
    # per nje model nga ato ku gabojne vazhdimisht disa modele.
    error_patterns = (
        misclassified.groupby("Algoritmet_qe_gabuan", dropna=False)
        .size().rename("Numri_i_mostrave").reset_index()
        .sort_values("Numri_i_mostrave", ascending=False)
    )
    error_patterns.to_csv(
        output_dir / "common_error_patterns.csv", index=False, encoding="utf-8-sig"
    )

    false_negatives = (
        pd.concat(false_negative_frames, ignore_index=True)
        if false_negative_frames
        else pd.DataFrame(columns=["ID", "Diagnoza_reale", "Algoritmi", "Parashikimi"])
    )
    false_negatives.to_csv(
        output_dir / "false_negative_malignant.csv",
        index=False, encoding="utf-8-sig",
    )

    # Arkivi ruan çdo rezultat; timestamp me mikrosekonda shmang përplasjet.
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    history_dir = output_dir / "history" / f"run_{timestamp}"
    history_confusion = history_dir / "confusion_matrices"
    history_confusion.mkdir(parents=True, exist_ok=True)

    for filename in [
        "metrics.csv", "misclassified_samples.csv",
        "false_negative_malignant.csv", "common_error_patterns.csv",
        "decision_tree_cv_results.csv", "experiment_metadata.json",
    ]:
        source = output_dir / filename
        if source.exists():
            shutil.copy2(source, history_dir / filename)

    for filename in [
        "descriptive_statistics.csv", "class_means.csv", "class_descriptive_statistics.csv",
        "oner_selection_comparison.csv",
        "diagnosis_distribution.png", "radius_mean_by_diagnosis.png",
        "area_mean_by_diagnosis.png", "concave_points_mean_by_diagnosis.png",
        "perimeter_worst_by_diagnosis.png", "correlation_matrix.png",
        "accuracy_comparison.png", "malignant_metrics.png",
        "macro_f1_comparison.png", "oner_rules.png", "decision_tree.png",
        "feature_importance.png", "feature_importance.csv",
    ]:
        source = output_dir / filename
        if source.exists():
            shutil.copy2(source, history_dir / filename)

    for image_path in confusion_dir.glob("*.png"):
        shutil.copy2(image_path, history_confusion / image_path.name)

    print("\n========== REZULTATET U RUAJTËN ==========")
    print(f"Rezultatet aktuale: {output_dir.resolve()}")
    print(f"Arkivi: {history_dir.resolve()}")
    print(f"Mostra me të paktën një gabim: {int(errors[error_columns].any(axis=1).sum())}")
    print(f"False Negatives (M → B), sipas të gjitha modeleve: {len(false_negatives)}")
