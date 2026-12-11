"""Shpjegime edukative per dashboard-in Breast Cancer Wisconsin."""

FEATURES = {
    "Radius": "Mesatarja e distancave nga qendra e berthames qelizore deri te pikat e konturit.",
    "Texture": "Devijimi standard i vlerave te intensitetit te shkalleve gri ne imazh.",
    "Perimeter": "Gjateesia e konturit te berthames qelizore.",
    "Area": "Siperfaqja e berthames qelizore.",
    "Smoothness": "Ndryshimi lokal ne gjatesite e rrezes se konturit.",
    "Compactness": "Mase e kompaktësise se formes; ne dataset llogaritet nga perimetri dhe siperfaqja.",
    "Concavity": "Ashpersia ose thellesia e pjeseve konkave te konturit.",
    "Concave_Points": "Numri/shkalla e pikave konkave ne konturin e berthames.",
    "Symmetry": "Masa e simetrise se berthames qelizore.",
    "Fractal_Dimension": "Mase e kompleksitetit te konturit, e bazuar ne afrimin e vijes bregdetare.",
}

VARIANTS = {
    "Mean": "Mean – mesatarja e matjeve per ate karakteristike.",
    "SE": "SE (Standard Error) – gabimi standard i matjes per ate karakteristike.",
    "Worst": "Worst – mesatarja e tre vlerave me te medha te asaj karakteristike.",
}

ALGORITHMS = {
    "KNN": {
        "what": "K-Nearest Neighbors klasifikon nje moster duke e krahasuar me mostrat me te aferta ne hapesiren e karakteristikave.",
        "how": "Llogarit distancen ndaj mostrave te trajnimit, merr K fqinjet me te afert dhe zgjedh klasen me te zakonshme. Ne kete projekt karakteristikat standardizohen dhe K zgjidhet me Stratified 5-Fold Cross Validation.",
        "strength": "I thjeshte per t'u kuptuar dhe mund te pershtatet me kufij jo-linear.",
        "limit": "Ndikohet nga shkalla e karakteristikave, zhurma dhe zgjedhja e K; parashikimi mund te ngadalesohet me shume te dhena.",
    },
    "OneR": {
        "what": "OneR krijon nje rregull klasifikimi duke perdorur vetem nje karakteristike.",
        "how": "Karakteristika ndahet ne intervale dhe per secilin interval mesohet klasa me e zakonshme. Ne kete projekt karakteristika zgjidhet me Stratified 5-Fold CV sipas F1-macro.",
        "strength": "Rregullat jane te lehta per t'u interpretuar dhe shpjeguar.",
        "limit": "Perdor vetem nje karakteristike dhe mund te humbase informacionin qe gjendet ne karakteristikat e tjera.",
    },
    "Gaussian Naive Bayes": {
        "what": "Klasifikues probabilistik qe perdor Teoremen e Bayes-it dhe modelon karakteristikat numerike me shperndarje Gaussiane.",
        "how": "Vlereson probabilitetin e seciles klase duke kombinuar probabilitetet e karakteristikave, nen supozimin e pavaresise kushtore.",
        "strength": "I shpejte, relativisht i thjeshte dhe mund te prodhoje probabilitete per klasat.",
        "limit": "Supozimi i pavaresise mund te mos jete realist kur karakteristikat jane te korreluara.",
    },
    "Decision Tree": {
        "what": "Peme vendimmarrjeje qe ndan te dhenat me pyetje dhe kushte mbi karakteristikat.",
        "how": "Ne cdo nyje zgjedh nje kusht qe ndan mostrat; deget vazhdojne deri te nje vendim ne gjethe. Parametrat zgjidhen me GridSearchCV dhe Stratified 5-Fold CV.",
        "strength": "Mund te interpretohet si nje seri rregullash dhe nuk kerkon standardizim te karakteristikave.",
        "limit": "Nje peme shume e thelle mund te mbipershtatet me te dhenat e trajnimit.",
    },
    "Random Forest": {
        "what": "Metode ansambli qe kombinon shume peme vendimmarrjeje.",
        "how": "Pemet trajnohen me mostra dhe nen-grupe karakteristikash; parashikimet kombinohen me votim. Hiperparametrat zgjidhen me GridSearchCV.",
        "strength": "Kombinimi i pemeve mund te jete me stabil se nje peme e vetme dhe te kape marredhenie komplekse.",
        "limit": "Eshte me pak i interpretueshem se nje peme e vetme dhe mund te kerkoje me shume kohe e burime.",
    },
}

CHART_EXPLANATIONS = {
    "diagnosis_distribution.png": (
        "Tregon sa mostra i perkasin seciles klase. B = beninj dhe M = malinj. "
        "Na ndihmon te shohim nese dataset-i ka klase me shume mostra se tjetra."
    ),
    "radius_mean_by_diagnosis.png": (
        "Krahason shperndarjen e Radius Mean per B dhe M. Radius mat distancen "
        "nga qendra e berthames deri te konturi; mbivendosja e kutive tregon se "
        "kjo karakteristike e vetme nuk i ndan ne menyre perfekte klasat."
    ),
    "area_mean_by_diagnosis.png": (
        "Krahason siperfaqen mesatare te berthamave per dy klasat. Shiko medianen, "
        "shperndarjen dhe mbivendosjen; grafiku tregon lidhje statistikore, jo diagnoze."
    ),
    "concave_points_mean_by_diagnosis.png": (
        "Krahason numrin/shkallen mesatare te pikave konkave ne kontur. Vlera me "
        "te larta mund te jene me te shpeshta ne disa mostra malinje, por nuk jane "
        "rregull i sigurt per nje moster individuale."
    ),
    "perimeter_worst_by_diagnosis.png": (
        "Krahason Perimeter Worst, pra mesataren e tre vlerave me te medha te "
        "perimetrit. Ndihmon te shihet dallimi i shperndarjeve mes B dhe M."
    ),
    "correlation_matrix.png": (
        "Tregon korrelacionin mes 30 karakteristikave. Vlera afer +1 tregojne "
        "lidhje pozitive, afer -1 lidhje negative dhe afer 0 lidhje lineare te dobet. "
        "Korrelacioni nuk provon shkak-pasoje."
    ),
    "accuracy_comparison.png": (
        "Krahason perqindjen e parashikimeve te sakta ne Test Set. Accuracy duhet "
        "lexuar bashke me Recall(M), Precision(M), Macro F1 dhe gabimet FN."
    ),
    "macro_f1_comparison.png": (
        "Krahason F1-macro, mesataren e F1 per dy klasat. Eshte e dobishme kur "
        "duam qe performanca ne B dhe M te kete peshe te barabarte."
    ),
    "malignant_metrics.png": (
        "Paraqet metrikat per klasen M. Recall(M) tregon sa mostra malinje reale "
        "u gjeten; Precision(M) tregon sa nga parashikimet M ishin realisht M."
    ),
    "feature_importance.png": (
        "Tregon sa shume perdoren karakteristikat ne ndarjet e Random Forest. "
        "Rendesia nuk provon se nje karakteristike shkakton semundje; karakteristikat "
        "e korreluara mund ta ndajne rendesine."
    ),
    "decision_tree.png": (
        "Vizualizon kushtet dhe deget e pemes se trajnuar. Nyjet permbajne pyetje "
        "mbi karakteristikat, ndersa gjethet japin klasifikimin."
    ),
}


def describe_feature(column_name):
    """Kthen pershkrimin e karakteristikes baze dhe formes se matjes."""
    for suffix, description in VARIANTS.items():
        marker = "_" + suffix
        if column_name.endswith(marker):
            base = column_name[:-len(marker)]
            if base in FEATURES:
                return {
                    "name": column_name.replace("_", " "),
                    "base": FEATURES[base],
                    "variant": description,
                }
    raise ValueError(f"Karakteristike e panjohur: {column_name}")
