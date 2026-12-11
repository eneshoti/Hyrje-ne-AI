"""Nderfaqe Streamlit per demonstrimin akademik te Breast Cancer Wisconsin."""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from main import COLUMNS, build_metrics, load_dataset
from models.decision_tree import train_decision_tree
from models.knn import run_knn
from models.naive_bayes import train_naive_bayes
from models.oner import _predict_with_rules, train_one_r
from models.random_forest import train_random_forest
from utils.prediction import build_feature_frame

st.set_page_config(
    page_title="Breast Cancer ML | AAB",
    page_icon=":microscope:",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = [column for column in COLUMNS if column not in {"ID", "Diagnosis"}]
TRANSLATIONS = {
    "Radius": "Rrezja",
    "Texture": "Tekstura",
    "Perimeter": "Perimetri",
    "Area": "Siperfaqja",
    "Smoothness": "Butesia e konturit",
    "Compactness": "Kompaktesia",
    "Concavity": "Konkaviteti",
    "Concave_Points": "Pikat konkave",
    "Symmetry": "Simetria",
    "Fractal_Dimension": "Dimensioni fraktal",
}


@st.cache_resource(show_spinner="Po trajnohen modelet ML per here te pare...")
def load_trained_models():
    """Trajnon modelet me ndarjen dhe seed-in e njejte te eksperimentit akademik."""
    data = load_dataset()
    X = data[FEATURES]
    y = data["Diagnosis"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {}
    test_predictions = {}

    models["KNN"], test_predictions["KNN"] = run_knn(
        X_train, X_test, y_train, y_test
    )
    models["OneR"], _, test_predictions["OneR"] = train_one_r(
        X_train, X_test, y_train, y_test
    )
    models["Naive Bayes"], test_predictions["Naive Bayes"] = train_naive_bayes(
        X_train, X_test, y_train, y_test
    )
    models["Decision Tree"], test_predictions["Decision Tree"] = train_decision_tree(
        X_train, X_test, y_train, y_test
    )
    models["Random Forest"], test_predictions["Random Forest"] = train_random_forest(
        X_train, X_test, y_train, y_test
    )

    evaluation = build_metrics(y_test, test_predictions, models)
    return data, models, evaluation


def predict_one(models, row):
    """Kthen parashikimin e secilit model per nje moster."""
    predictions = {
        "Random Forest": str(models["Random Forest"].predict(row)[0]),
        "KNN": str(models["KNN"].predict(row)[0]),
        "Naive Bayes": str(models["Naive Bayes"].predict(row)[0]),
        "Decision Tree": str(models["Decision Tree"].predict(row)[0]),
    }
    one_r = models["OneR"]
    bins = one_r["discretizer"].transform(
        row[[next(
            feature for feature in FEATURES
            if feature == one_r["discretizer"].feature_names_in_[0]
        )]]
    ).astype(int).ravel()
    predictions["OneR"] = str(
        _predict_with_rules(bins, one_r["rules"], one_r["default_class"])[0]
    )
    return predictions


def readable_feature_name(feature):
    parts = feature.rsplit("_", 1)
    base = TRANSLATIONS.get(parts[0], parts[0].replace("_", " "))
    suffix = parts[1] if len(parts) == 2 else ""
    suffix_label = {
        "Mean": "Mesatarja",
        "SE": "Gabimi standard",
        "Worst": "Vlerat me te medha",
    }.get(suffix, suffix)
    return f"{base} — {suffix_label}" if suffix_label else base


st.title("Breast Cancer Wisconsin")
st.subheader("Aplikacion demonstrues i klasifikimit me Machine Learning")
st.markdown(
    "Plotëso 30 matjet numerike të mostrës qelizore për të parë si e klasifikojnë "
    "mostrën modelet e trajnuara në dataset-in Wisconsin."
)
st.warning(
    "**Vetëm për qëllime akademike.** Ky aplikacion nuk është pajisje mjekësore, "
    "nuk vendos diagnozë dhe nuk duhet të përdoret për vendime klinike. "
    "Rezultati është parashikim algoritmik mbi një dataset kërkimor."
)

with st.sidebar:
    st.header("Rreth aplikacionit")
    st.write("**Dataset:** Breast Cancer Wisconsin (Diagnostic)")
    st.write("**Modelet:** Random Forest, KNN, Naive Bayes, Decision Tree dhe OneR")
    st.write("**Hyrja:** 30 karakteristika numerike të nxjerra nga imazhi FNA.")
    st.caption(
        "Mos vendos emra, numra personalë, ID pacientësh ose të dhëna të tjera "
        "identifikuese. Aplikacioni nuk ka nevojë për to."
    )

try:
    with st.spinner("Duke përgatitur modelet..."):
        data, models, evaluation = load_trained_models()
except Exception as exc:
    st.error(f"Modelet nuk mund të ngarkoheshin: {exc}")
    st.stop()

st.success("Modelet u përgatitën. Trajnimi ruhet në cache gjatë sesionit të aplikacionit.")

st.header("1. Të dhënat e mostrës")
st.info(
    "Këto nuk janë fusha si mosha, pesha apo simptomat. Janë matje numerike "
    "të bërthamave qelizore të nxjerra nga imazhe FNA. Duhet të përdoren vlera "
    "të prodhuara nga i njëjti proces matjeje si dataset-i."
)

with st.form("sample_features_form"):
    st.caption(
        "Vlerat fillestare janë medianat e dataset-it dhe shërbejnë vetëm si shembull. "
        "Ndryshoji me matjet e mostrës që dëshiron të testosh."
    )
    input_values = {}
    groups = [
        ("Mesataret (Mean)", [f for f in FEATURES if f.endswith("_Mean")]),
        ("Gabimet standarde (SE)", [f for f in FEATURES if f.endswith("_SE")]),
        ("Vlerat më të mëdha (Worst)", [f for f in FEATURES if f.endswith("_Worst")]),
    ]
    group_columns = st.columns(3)
    for group_column, (group_title, group_features) in zip(group_columns, groups):
        with group_column:
            st.markdown(f"**{group_title}**")
            for feature in group_features:
                default_value = float(data[feature].median())
                input_values[feature] = st.number_input(
                    readable_feature_name(feature),
                    min_value=0.0,
                    value=default_value,
                    step=0.0001,
                    format="%.6f",
                    key=f"feature_{feature}",
                    help=f"Emri teknik: {feature}",
                )
    submitted = st.form_submit_button(
        "Analizo mostrën",
        type="primary",
        use_container_width=True,
    )

if submitted:
    try:
        sample = build_feature_frame(input_values, FEATURES)
    except (TypeError, ValueError) as exc:
        st.error(f"Të dhënat nuk janë të vlefshme: {exc}")
        st.stop()

    out_of_range = [
        feature for feature in FEATURES
        if (
            sample.iloc[0][feature] < data[feature].min()
            or sample.iloc[0][feature] > data[feature].max()
        )
    ]
    if out_of_range:
        st.warning(
            f"{len(out_of_range)} matje janë jashtë intervalit të vërejtur në dataset. "
            "Modeli prapë jep parashikim, por besueshmëria mund të jetë më e ulët."
        )

    predictions = predict_one(models, sample)
    primary = predictions["Random Forest"]

    st.header("2. Rezultati i modeleve")
    if primary == "M":
        st.warning(
            "**Random Forest e klasifikon këtë mostër si Malinje (M).** "
            "Ky është vetëm rezultat algoritmik, jo diagnozë mjekësore."
        )
    else:
        st.success(
            "**Random Forest e klasifikon këtë mostër si Beninje (B).** "
            "Ky rezultat nuk përjashton sëmundje dhe nuk është diagnozë mjekësore."
        )

    result_rows = [
        {
            "Algoritmi": name,
            "Parashikimi": (
                "Beninje (B)" if label == "B" else "Malinje (M)"
            ),
        }
        for name, label in predictions.items()
    ]
    st.dataframe(pd.DataFrame(result_rows), hide_index=True, use_container_width=True)

    malignant_votes = sum(value == "M" for value in predictions.values())
    st.metric("Modele që parashikuan M", f"{malignant_votes} / {len(predictions)}")
    st.caption(
        "Numri i modeleve që bien dakord nuk është probabilitet dhe nuk tregon "
        "shkallën e sigurisë klinike."
    )

st.divider()
st.header("3. Performanca e modeleve në Test Set")
st.caption(
    "Këto janë rezultatet e vlerësimit të modeleve në ndarjen fikse 20% Test, "
    "jo rezultatet e mostrës që plotësove."
)
metric_columns = st.columns(3)
best_row = evaluation.iloc[0]
metric_columns[0].metric("Modeli me Macro F1 më të lartë", best_row["Algoritmi"])
metric_columns[1].metric("Macro F1", f"{best_row['Macro F1 (%)']:.2f}%")
rf_row = evaluation.loc[evaluation["Algoritmi"] == "Random Forest"].iloc[0]
metric_columns[2].metric("Random Forest Accuracy", f"{rf_row['Accuracy (%)']:.2f}%")

st.dataframe(
    evaluation[
        [
            "Algoritmi",
            "Accuracy (%)",
            "Macro F1 (%)",
            "Recall (M) (%)",
            "False Positives",
            "False Negatives",
        ]
    ],
    hide_index=True,
    use_container_width=True,
)
st.bar_chart(evaluation.set_index("Algoritmi")[["Macro F1 (%)"]])

with st.expander("Çfarë nënkuptojnë matjet?"):
    st.markdown(
        """
        - **Mean:** mesatarja e matjeve të karakteristikës.
        - **SE:** gabimi standard i matjes.
        - **Worst:** mesatarja e tre vlerave më të mëdha për karakteristikën.
        - **B:** klasë beninje në dataset.
        - **M:** klasë malinje në dataset.

        Aplikacioni nuk ruan historik pacientësh apo të dhëna të futura në databazë.
        Përdor vetëm vlerat në memorie për parashikimin aktual.
        """
    )

st.caption(
    "Projekt akademik — Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository."
)
