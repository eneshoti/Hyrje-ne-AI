"""Dashboard interaktiv per projektin Breast Cancer Wisconsin."""

from pathlib import Path
import random

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from main import COLUMNS, build_metrics, load_dataset
from models.decision_tree import train_decision_tree
from models.knn import run_knn
from models.naive_bayes import train_naive_bayes
from models.oner import _predict_with_rules, train_one_r
from models.random_forest import train_random_forest
from utils.education import ALGORITHMS, CHART_EXPLANATIONS, describe_feature
from utils.prediction import build_feature_frame

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FEATURES = [column for column in COLUMNS if column not in {"ID", "Diagnosis"}]
SEED = 42

st.set_page_config(
    page_title="Breast Cancer AI Research Lab",
    page_icon=":microscope:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Po trajnohen modelet per here te pare...")
def load_lab():
    """Trajnon modelet me ndarjen fikse dhe kthen mostrat e Test Set."""
    data = load_dataset()
    X = data[FEATURES]
    y = data["Diagnosis"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    models = {}
    predictions = {}
    models["KNN"], predictions["KNN"] = run_knn(
        X_train, X_test, y_train, y_test
    )
    models["OneR"], one_r_feature, predictions["OneR"] = train_one_r(
        X_train, X_test, y_train, y_test
    )
    models["Naive Bayes"], predictions["Naive Bayes"] = train_naive_bayes(
        X_train, X_test, y_train, y_test
    )
    models["Decision Tree"], predictions["Decision Tree"] = train_decision_tree(
        X_train, X_test, y_train, y_test
    )
    models["Random Forest"], predictions["Random Forest"] = train_random_forest(
        X_train, X_test, y_train, y_test
    )

    metrics = build_metrics(y_test, predictions, models)
    test_rows = data.loc[X_test.index].reset_index(drop=True)
    test_features = X_test.reset_index(drop=True)
    test_labels = y_test.reset_index(drop=True)

    return data, models, metrics, test_rows, test_features, test_labels, one_r_feature


def predict_sample(models, one_r_feature, sample):
    """Kthen parashikimet e pese modeleve per nje moster te vetme."""
    predictions = {
        "KNN": str(models["KNN"].predict(sample)[0]),
        "Naive Bayes": str(models["Naive Bayes"].predict(sample)[0]),
        "Decision Tree": str(models["Decision Tree"].predict(sample)[0]),
        "Random Forest": str(models["Random Forest"].predict(sample)[0]),
    }
    one_r = models["OneR"]
    bins = one_r["discretizer"].transform(sample[[one_r_feature]]).astype(int).ravel()
    predictions["OneR"] = str(
        _predict_with_rules(bins, one_r["rules"], one_r["default_class"])[0]
    )
    return predictions


def show_chart(filename, title):
    """Shfaq vetem grafik ekzistues dhe shpjegimin perkates."""
    path = RESULTS / filename
    if not path.exists():
        st.caption(f"Grafiku {filename} nuk eshte krijuar ende. Ekzekuto python main.py.")
        return
    st.image(str(path), caption=title, use_container_width=True)
    explanation = CHART_EXPLANATIONS.get(filename)
    if explanation:
        st.info(explanation)


st.title("Breast Cancer AI Research Lab")
st.caption("Eksplorim i dataset-it, Machine Learning dhe interpretim i rezultateve")
st.warning(
    "**Projekt edukativ, jo mjet diagnostikues.** Modeli nuk zëvendëson mjekun "
    "dhe rezultatet nuk duhet të përdoren për vendime klinike."
)

with st.sidebar:
    st.header("Navigimi")
    page = st.radio(
        "Zgjidh seksionin",
        [
            "Përmbledhje",
            "Mëso dhe kupto",
            "Eksploro dataset-in",
            "Krahaso modelet",
            "Laboratori i testimit",
            "Analiza e gabimeve",
        ],
    )
    st.divider()
    st.caption("Dataset: Breast Cancer Wisconsin (Diagnostic)")
    st.caption("Train/Test: 80% / 20% | Stratified | Seed 42")

try:
    with st.spinner("Po përgatitet eksperimenti dhe Test Set..."):
        data, models, metrics, test_rows, test_features, test_labels, one_r_feature = load_lab()
except Exception as exc:
    st.error(f"Modelet nuk mund të ngarkoheshin: {exc}")
    st.stop()

if page == "Përmbledhje":
    st.header("Përmbledhje e projektit")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mostra", f"{len(data):,}")
    c2.metric("Karakteristika", len(FEATURES))
    c3.metric("Beninje (B)", int((data["Diagnosis"] == "B").sum()))
    c4.metric("Malinje (M)", int((data["Diagnosis"] == "M").sum()))

    st.subheader("Qëllimi")
    st.write(
        "Projekti krahason pesë algoritme për të studiuar nëse matjet numerike "
        "të bërthamave qelizore ndihmojnë në dallimin e mostrave me etiketë B dhe M."
    )
    st.subheader("Metodologjia")
    st.markdown(
        "- Ndarje Train/Test: 80% / 20%, stratified, random_state=42.\n"
        "- Optimizimi dhe përzgjedhja kryhen vetëm në Train Set.\n"
        "- Përdoret Stratified 5-Fold Cross Validation sipas konfigurimit të secilit model.\n"
        "- Test Set ruhet për vlerësimin përfundimtar dhe demonstrimin e mostrave të papara."
    )
    st.subheader("Rezultatet në Test Set")
    st.dataframe(metrics, use_container_width=True, hide_index=True)

elif page == "Mëso dhe kupto":
    st.header("Mëso dhe kupto")
    st.subheader("Çfarë janë tumoret beninje dhe malinje?")
    left, right = st.columns(2)
    with left:
        st.markdown("### Beninj (B)")
        st.write(
            "Tumori beninj nuk është kancer. Zakonisht nuk invadon indet përreth "
            "dhe nuk përhapet në pjesë të tjera të trupit. Disa tumore beninje "
            "mund të kërkojnë kontroll ose trajtim mjekësor."
        )
    with right:
        st.markdown("### Malinj (M)")
        st.write(
            "Tumori malinj është kancer. Mund të invadojë indet përreth dhe, "
            "në disa raste, të përhapet në pjesë të tjera të trupit (metastazë)."
        )
    st.info("Në dataset: B = Benign (beninj); M = Malignant (malinj).")

    st.divider()
    st.subheader("Si funksionojnë algoritmet?")
    for name, details in ALGORITHMS.items():
        with st.expander(name):
            st.write("**Çfarë është?** " + details["what"])
            st.write("**Si funksionon në këtë projekt?** " + details["how"])
            st.write("**Përparësi:** " + details["strength"])
            st.write("**Kufizim:** " + details["limit"])

    st.divider()
    st.subheader("30 karakteristikat e dataset-it")
    st.write(
        "Dataset-i ka 10 karakteristika bazë, secila e paraqitur në tri forma, "
        "pra gjithsej 30 karakteristika numerike."
    )
    st.markdown(
        "- **Mean:** mesatarja e matjeve të karakteristikës.\n"
        "- **SE:** gabimi standard i matjes së karakteristikës.\n"
        "- **Worst:** mesatarja e tre vlerave më të mëdha të karakteristikës."
    )
    for feature in FEATURES:
        details = describe_feature(feature)
        with st.expander(details["name"]):
            st.write("**Çfarë mat?** " + details["base"])
            st.write("**Forma e matjes:** " + details["variant"])

elif page == "Eksploro dataset-in":
    st.header("Eksploro dataset-in")
    st.write(
        "Dataset-i përmban 569 mostra. ID identifikon mostrën; Diagnosis është "
        "etiketa reale B ose M. ID dhe Diagnosis nuk përdoren si karakteristika hyrëse."
    )
    st.dataframe(data.head(15), use_container_width=True, hide_index=True)
    st.subheader("Grafikët ekzistues të analizës së të dhënave")
    charts = [
        ("Shpërndarja e diagnozave", "diagnosis_distribution.png"),
        ("Radius Mean sipas diagnozës", "radius_mean_by_diagnosis.png"),
        ("Area Mean sipas diagnozës", "area_mean_by_diagnosis.png"),
        ("Concave Points Mean sipas diagnozës", "concave_points_mean_by_diagnosis.png"),
        ("Perimeter Worst sipas diagnozës", "perimeter_worst_by_diagnosis.png"),
        ("Matrica e korrelacionit", "correlation_matrix.png"),
    ]
    for title, filename in charts:
        with st.expander(title):
            show_chart(filename, title)

elif page == "Krahaso modelet":
    st.header("Krahaso modelet")
    st.write(
        "Të gjitha modelet vlerësohen në të njëjtin Test Set. Mos e interpreto "
        "Accuracy të vetme: shiko edhe Macro F1 dhe Recall(M), sidomos për gabimet FN."
    )
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    for title, filename in [
        ("Krahasimi i Accuracy", "accuracy_comparison.png"),
        ("Krahasimi i Macro F1", "macro_f1_comparison.png"),
        ("Metrikat për klasën malinje", "malignant_metrics.png"),
    ]:
        with st.expander(title):
            show_chart(filename, title)
    with st.expander("Rëndësia e karakteristikave në Random Forest"):
        show_chart("feature_importance.png", "Rëndësia e karakteristikave")
    with st.expander("Struktura e Decision Tree"):
        show_chart("decision_tree.png", "Pema e vendimmarrjes")

elif page == "Laboratori i testimit":
    st.header("Laboratori i testimit")
    test_mode = st.radio(
        "Zgjidh mënyrën e testimit",
        ["Mostër nga dataset-i", "Rast i ri – fut vlerat manualisht"],
        horizontal=True,
        key="lab_test_mode",
    )

    if test_mode == "Mostër nga dataset-i":
        st.write(
            "Zgjidh një mostër nga Test Set; të 30 karakteristikat merren "
            "automatikisht nga dataset-i."
        )
        ids = test_rows["ID"].astype(str).tolist()
        if "selected_test_id" not in st.session_state or st.session_state["selected_test_id"] not in ids:
            st.session_state["selected_test_id"] = ids[0]

        if st.button("Zgjidh një mostër rastësisht"):
            st.session_state["selected_test_id"] = random.choice(ids)

        selected_id = st.selectbox(
            "Zgjidh ID-në e mostrës së Test Set",
            ids,
            key="selected_test_id",
        )
        position = ids.index(selected_id)
        sample_values = test_features.iloc[[position]]

        st.caption(
            "Mostrat vijnë nga ndarja e veçantë Test Set. Etiketa reale nuk shfaqet "
            "derisa të ekzekutosh testimin."
        )
        with st.expander("Shfaq 30 karakteristikat e kësaj mostre", expanded=True):
            feature_table = pd.DataFrame({
                "Karakteristika": FEATURES,
                "Vlera": [float(sample_values.iloc[0][name]) for name in FEATURES],
            })
            st.dataframe(feature_table, use_container_width=True, hide_index=True)

        if st.button("Testo me të pesë algoritmet", type="primary"):
            predictions = predict_sample(models, one_r_feature, sample_values)
            true_label = str(test_labels.iloc[position])
            st.subheader(f"Rezultatet për mostrën {selected_id}")
            st.metric(
                "Etiketa reale në dataset",
                "Beninj (B)" if true_label == "B" else "Malinj (M)",
            )
            result_rows = []
            for model_name, predicted in predictions.items():
                result_rows.append({
                    "Algoritmi": model_name,
                    "Parashikimi": "Beninj (B)" if predicted == "B" else "Malinj (M)",
                    "Rezultati": "Saktë" if predicted == true_label else "Gabim",
                })
            st.dataframe(pd.DataFrame(result_rows), use_container_width=True, hide_index=True)
            correct = sum(row["Rezultati"] == "Saktë" for row in result_rows)
            st.metric("Modele që klasifikuan saktë", f"{correct}/5")
            st.caption(
                "Kjo mostër nuk është përdorur për trajnim. Demonstrimi është edukativ "
                "dhe nuk përbën diagnozë mjekësore."
            )

    else:
        st.write(
            "Fut vlerat numerike të një rasti të ri. Të gjitha 30 karakteristikat "
            "duhet të jenë të plotësuara; rasti nuk krahasohet me etiketat e dataset-it."
        )
        st.info(
            "Përdor matje të nxjerra me të njëjtën metodologji si dataset-i "
            "Wisconsin (matje të bërthamave qelizore nga imazhe FNA). Mos vendos "
            "vlera të hamendësuara ose matje nga metoda të tjera."
        )

        if st.button("Pastro të gjitha vlerat", key="clear_manual_values"):
            for feature in FEATURES:
                st.session_state.pop(f"manual_{feature}", None)
            st.session_state.pop("manual_prediction_result", None)

        with st.form("manual_prediction_form"):
            st.subheader("30 karakteristikat numerike")
            input_columns = st.columns(3)
            manual_values = {}
            for index, feature in enumerate(FEATURES):
                details = describe_feature(feature)
                with input_columns[index % 3]:
                    manual_values[feature] = st.number_input(
                        label=feature,
                        min_value=0.0,
                        value=None,
                        step=0.0001,
                        format="%.6f",
                        key=f"manual_{feature}",
                        help=f"{details['base']} {details['variant']}",
                    )
            submitted = st.form_submit_button(
                "Testo rastin me të pesë algoritmet",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            try:
                manual_sample = build_feature_frame(manual_values, FEATURES)
                manual_predictions = predict_sample(
                    models, one_r_feature, manual_sample
                )
                st.session_state["manual_prediction_result"] = {
                    "values": manual_values,
                    "predictions": manual_predictions,
                }
            except (TypeError, ValueError) as exc:
                st.session_state.pop("manual_prediction_result", None)
                st.error(
                    "Nuk mund të kryhet testimi. Plotëso të 30 fushat me vlera "
                    f"numerike jo-negative. Detajet: {exc}"
                )

        manual_result = st.session_state.get("manual_prediction_result")
        if manual_result:
            st.divider()
            st.subheader("Rezultatet për rastin e ri")
            result_rows = [
                {
                    "Algoritmi": model_name,
                    "Parashikimi": "Beninj (B)" if predicted == "B" else "Malinj (M)",
                }
                for model_name, predicted in manual_result["predictions"].items()
            ]
            st.dataframe(
                pd.DataFrame(result_rows),
                use_container_width=True,
                hide_index=True,
            )
            malignant_votes = sum(
                value == "M" for value in manual_result["predictions"].values()
            )
            st.metric("Modele që parashikuan malinj (M)", f"{malignant_votes}/5")
            with st.expander("Kontrollo vlerat e futura"):
                st.dataframe(
                    pd.DataFrame({
                        "Karakteristika": FEATURES,
                        "Vlera": [
                            manual_result["values"][name] for name in FEATURES
                        ],
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            st.warning(
                "Rasti i ri nuk ka etiketë reale të konfirmuar. Prandaj nuk mund "
                "të llogaritet nëse parashikimi është i saktë. Ky rezultat është "
                "vetëm demonstrim akademik, jo diagnozë mjekësore."
            )

elif page == "Analiza e gabimeve":
    st.header("Analiza e gabimeve")
    columns = [
        "Algoritmi", "False Positives", "False Negatives",
        "Precision (M) (%)", "Recall (M) (%)", "F1-Score (M) (%)",
    ]
    st.dataframe(metrics[columns], use_container_width=True, hide_index=True)
    st.markdown(
        "- **False Negative (FN):** mostra është realisht malinje (M), por modeli parashikon B.\n"
        "- **False Positive (FP):** mostra është realisht beninje (B), por modeli parashikon M.\n"
        "- **Recall(M):** pjesa e mostrave reale malinje që modeli identifikon."
    )
    st.warning(
        "Në kontekst mjekësor, False Negative është gabim me rëndësi të veçantë. "
        "Rezultatet këtu janë vetëm për studim akademik."
    )
    st.info(
        "Disa raste malinje janë të vështira për shumicën e modeleve. "
        "Mostrat 859983 dhe 90291 u klasifikuan gabimisht si beninje nga katër modele "
        "(KNN, Naive Bayes, Decision Tree dhe Random Forest). Kjo sugjeron se vështirësia "
        "nuk varet vetëm nga algoritmi, por edhe nga veçoritë e këtyre mostrave."
    )
    for model_name, filename in [
        ("KNN", "knn.png"),
        ("OneR", "oner.png"),
        ("Naive Bayes", "naive_bayes.png"),
        ("Decision Tree", "decision_tree.png"),
        ("Random Forest", "random_forest.png"),
    ]:
        with st.expander(f"Confusion Matrix – {model_name}"):
            path = RESULTS / "confusion_matrices" / filename
            if path.exists():
                st.image(str(path), use_container_width=True)
                st.caption(
                    "Rreshtat paraqesin klasën reale (B, M), kolonat klasën e parashikuar. "
                    "Qelizat jashtë diagonales janë gabime."
                )
            else:
                st.caption("Ekzekuto python main.py për të krijuar këtë grafik.")

st.sidebar.divider()
st.sidebar.caption("Breast Cancer Wisconsin (Diagnostic) | Projekt edukativ, jo mjet diagnostikues.")
