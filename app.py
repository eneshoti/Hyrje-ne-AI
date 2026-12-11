"""Dashboard interaktiv per projektin Breast Cancer Wisconsin."""

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.education import ALGORITHMS, FEATURE_BASES, SUFFIXES, all_feature_descriptions
from utils.prediction import predict_sample, train_prediction_lab

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

st.set_page_config(
    page_title="Breast Cancer AI Research Lab",
    page_icon="🧬",
    layout="wide",
)

st.title("Breast Cancer AI Research Lab")
st.caption("Eksplorimi i dataset-it, krahasimi i algoritmeve dhe demonstrimi i Machine Learning")

st.warning(
    "Ky aplikacion eshte projekt edukativ dhe demonstrues. Nuk eshte pajisje mjekesore "
    "dhe nuk duhet te perdoret per diagnoze apo vendime klinike."
)


@st.cache_resource(show_spinner=False)
def get_lab():
    return train_prediction_lab()


with st.spinner("Po trajnohen modelet dhe po pergatitet Test Set. Kjo behet vetem nje here per sesionin e cache-it..."):
    lab = get_lab()

pages = [
    "Overview",
    "Learn & Understand",
    "Data Explorer",
    "Model Comparison",
    "Prediction Lab",
    "Error Analysis",
]
page = st.sidebar.radio("Navigimi", pages)

if page == "Overview":
    st.header("Permbledhje e projektit")
    data = lab["data"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mostra gjithsej", f"{len(data):,}")
    c2.metric("Karakteristika", len(lab["feature_names"]))
    c3.metric("Beninje (B)", int((data["Diagnosis"] == "B").sum()))
    c4.metric("Malinje (M)", int((data["Diagnosis"] == "M").sum()))

    st.subheader("Qellimi")
    st.write(
        "Projekti krahason pese algoritme te klasifikimit per te studiuar nese "
        "karakteristikat numerike te berthamave qelizore ndihmojne ne dallimin "
        "e mostrave me etikete beninje (B) dhe malinje (M)."
    )
    st.subheader("Metodologjia")
    st.markdown(
        "- Ndarje Train/Test: 80% / 20%, stratified, random_state=42.\n"
        "- Perzgjedhja dhe optimizimi kryhen vetem ne Train Set.\n"
        "- Stratified 5-Fold Cross Validation perdoret sipas konfigurimit te secilit model.\n"
        "- Test Set ruhet per vleresimin perfundimtar dhe demonstrimin e mostrave te papara gjate trajnimit."
    )
    st.subheader("Rezultatet ne Test Set")
    st.dataframe(lab["metrics"], use_container_width=True, hide_index=True)

elif page == "Learn & Understand":
    st.header("Learn & Understand")
    st.subheader("Tumoret beninje dhe malinje")
    left, right = st.columns(2)
    with left:
        st.markdown("### Beninj (B)")
        st.write(
            "Tumori beninj nuk eshte kancer. Zakonisht nuk invadon indet perreth "
            "dhe nuk perhapet ne pjese te tjera te trupit. Disa tumore beninje "
            "mund te kerkojne kontroll ose trajtim mjekesor."
        )
    with right:
        st.markdown("### Malinj (M)")
        st.write(
            "Tumori malinj eshte kancer. Mund te invadoje indet perreth dhe, "
            "ne disa raste, te perhapet ne pjese te tjera te trupit (metastaze)."
        )
    st.info("B = Benign (beninj) | M = Malignant (malinj). Keto jane etiketat e dataset-it.")

    st.divider()
    st.subheader("Si funksionojne algoritmet?")
    for name, explanation in ALGORITHMS.items():
        with st.expander(name):
            st.write("**Cfare eshte?** " + explanation["what"])
            st.write("**Si funksionon ne kete projekt?** " + explanation["how"])
            st.write("**Perparesi:** " + explanation["strength"])
            st.write("**Kufizim:** " + explanation["limit"])

    st.divider()
    st.subheader("30 karakteristikat e dataset-it")
    st.write(
        "Dataset-i permban 10 karakteristika baze. Secila paraqitet ne tri forma: "
        "Mean, SE dhe Worst, duke krijuar gjithsej 30 karakteristika numerike."
    )
    st.markdown(
        "- **Mean:** mesatarja e matjeve.\n"
        "- **SE:** gabimi standard i vleresimit.\n"
        "- **Worst:** mesatarja e tre vlerave me te medha per ate karakteristike."
    )
    for feature in all_feature_descriptions(lab["feature_names"]):
        with st.expander(feature["name"]):
            st.write("**Cfare mat?** " + feature["base"])
            st.write("**Forma e matjes:** " + feature["variant"])

elif page == "Data Explorer":
    st.header("Data Explorer")
    data = lab["data"]
    st.write("Dataset-i origjinal me 569 mostra, 30 karakteristika, ID dhe diagnozen reale.")
    st.dataframe(data.head(20), use_container_width=True, hide_index=True)
    st.subheader("Shperndarja e klasave")
    counts = data["Diagnosis"].value_counts().reindex(["B", "M"]).rename(
        index={"B": "Beninj (B)", "M": "Malinj (M)"}
    )
    st.bar_chart(counts)
    st.subheader("Grafiket ekzistuese te projektit")
    chart_files = [
        ("Shperndarja e diagnozave", "diagnosis_distribution.png"),
        ("Radius Mean sipas diagnozes", "radius_mean_by_diagnosis.png"),
        ("Area Mean sipas diagnozes", "area_mean_by_diagnosis.png"),
        ("Concave Points Mean sipas diagnozes", "concave_points_mean_by_diagnosis.png"),
        ("Perimeter Worst sipas diagnozes", "perimeter_worst_by_diagnosis.png"),
        ("Matrica e korrelacionit", "correlation_matrix.png"),
    ]
    available = [(label, RESULTS_DIR / filename) for label, filename in chart_files
                 if (RESULTS_DIR / filename).exists()]
    if not available:
        st.caption("Grafiket shfaqen pasi te ekzekutohet python main.py.")
    for label, path in available:
        with st.expander(label, expanded=(label == "Shperndarja e diagnozave")):
            st.image(str(path), use_container_width=True)

elif page == "Model Comparison":
    st.header("Model Comparison")
    st.write(
        "Krahasimi bazohet ne te njejtat mostra te Test Set. Macro F1 balancon "
        "performancen mes dy klasave; Recall(M) tregon sa raste malinje reale "
        "u identifikuan nga modeli."
    )
    st.dataframe(lab["metrics"], use_container_width=True, hide_index=True)
    st.subheader("Grafiket ekzistuese te krahasimit")
    for label, filename in [
        ("Krahasimi i Accuracy", "accuracy_comparison.png"),
        ("Krahasimi i Macro F1", "macro_f1_comparison.png"),
        ("Metrikat per klasen malinje", "malignant_metrics.png"),
    ]:
        path = RESULTS_DIR / filename
        if path.exists():
            st.image(str(path), caption=label, use_container_width=True)
    st.caption(
        "Nuk shpallet nje model fitues vetem nga Accuracy. Duhet te shqyrtohen "
        "Macro F1, Recall(M), Precision(M) dhe False Negative."
    )

elif page == "Prediction Lab":
    st.header("Prediction Lab")
    st.write(
        "Zgjidh nje moster qe i perket Test Set. Tridhjete karakteristikat "
        "plotesohen automatikisht nga dataset-i; nuk ke nevoje t'i shkruash manualisht."
    )
    test_rows = lab["test_rows"]
    ids = test_rows["ID"].astype(str).tolist()
    selected_id = st.selectbox("Zgjidh ID-ne e mostres", ids)
    selected_position = ids.index(selected_id)
    selected_row = test_rows.iloc[selected_position]
    feature_values = lab["test_features"].iloc[selected_position]

    if st.button("Zgjidh moster rastesisht"):
        import random
        selected_id = random.choice(ids)
        st.session_state["random_sample_id"] = selected_id
        st.rerun()
    if st.session_state.get("random_sample_id") in ids:
        random_id = st.session_state.pop("random_sample_id")
        st.info(
            f"Mostra e zgjedhur rastesisht: {random_id}. "
            "Zgjidhe kete ID ne listen siper per ta testuar."
        )

    with st.expander("Shfaq 30 karakteristikat e mostres", expanded=True):
        feature_table = pd.DataFrame({
            "Karakteristika": lab["feature_names"],
            "Vlera": [float(feature_values[name]) for name in lab["feature_names"]],
        })
        st.dataframe(feature_table, use_container_width=True, hide_index=True)

    if st.button("Testo me te pese algoritmet", type="primary"):
        predictions = predict_sample(lab, feature_values)
        true_label = str(selected_row["Diagnosis"])
        st.subheader(f"Rezultatet per mostren {selected_id}")
        st.caption("Etiketa reale shfaqet vetem pas ekzekutimit te testimit.")
        st.metric("Etiketa reale ne dataset", "Beninj (B)" if true_label == "B" else "Malinj (M)")
        rows = []
        for model_name, predicted in predictions.items():
            rows.append({
                "Algoritmi": model_name,
                "Parashikimi": "Beninj (B)" if predicted == "B" else "Malinj (M)",
                "Rezultati": "Sakte" if predicted == true_label else "Gabim",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        correct = sum(item["Rezultati"] == "Sakte" for item in rows)
        st.metric("Modele qe klasifikuan sakte", f"{correct}/5")
        st.caption(
            "Ky eshte demonstrim mbi nje moster te Test Set, jo rezultat diagnostik."
        )

elif page == "Error Analysis":
    st.header("Error Analysis")
    metrics = lab["metrics"].copy()
    columns = [
        "Algoritmi", "False Positives", "False Negatives",
        "Precision (M) (%)", "Recall (M) (%)", "F1-Score (M) (%)",
    ]
    st.dataframe(metrics[columns], use_container_width=True, hide_index=True)
    st.markdown(
        "- **False Negative (FN):** mostra eshte malinje (M), por modeli parashikon beninje (B).\n"
        "- **False Positive (FP):** mostra eshte beninje (B), por modeli parashikon malinje (M).\n"
        "- **Recall(M):** pjesa e mostrave reale malinje qe modeli identifikon."
    )
    st.warning(
        "Ne nje kontekst real mjekesor, False Negative eshte gabim me rendesi te vecante. "
        "Rezultatet ketu jane vetem per studim akademik."
    )

st.sidebar.divider()
st.sidebar.caption("Breast Cancer Wisconsin (Diagnostic) | Projekt edukativ, jo mjet diagnostik.")
