"""Tekste edukative per dashboard-in Breast Cancer Wisconsin."""

FEATURE_BASES = {
    "Radius": "Mesatarja e distancave nga qendra e berthames qelizore deri te pikat e konturit.",
    "Texture": "Devijimi standard i vlerave te intensitetit te shkalleve gri ne imazh.",
    "Perimeter": "Gjateesia e konturit te berthames qelizore.",
    "Area": "Siperfaqja e berthames qelizore.",
    "Smoothness": "Ndryshimi lokal ne gjatesite e rrezes se konturit.",
    "Compactness": "Mase e kompaktësise, e llogaritur nga perimetri dhe siperfaqja.",
    "Concavity": "Ashpersia ose thellesia e pjeseve konkave te konturit.",
    "Concave_Points": "Numri/shkalla e pikave konkave ne konturin e berthames.",
    "Symmetry": "Masa e simetrise se berthames qelizore.",
    "Fractal_Dimension": "Mase e kompleksitetit te konturit, e lidhur me afrimin e vijes bregdetare.",
}

SUFFIXES = {
    "Mean": "Mean – mesatarja e matjeve per ate karakteristike.",
    "SE": "SE (Standard Error) – gabimi standard i vleresimit te karakteristikes.",
    "Worst": "Worst – mesatarja e tre vlerave me te medha te asaj karakteristike.",
}

ALGORITHMS = {
    "KNN": {
        "what": "K-Nearest Neighbors klasifikon nje moster duke krahasuar me mostrat me te aferta ne hapesiren e karakteristikave.",
        "how": "Llogarit distancen ndaj mostrave te trajnimit, merr K fqinjet me te afert dhe zgjedh klasen me te zakonshme. Ne kete projekt K zgjidhet me Stratified 5-Fold CV dhe karakteristikat standardizohen.",
        "strength": "I thjeshte per t'u kuptuar dhe mund te pershtatet me kufij jo-linear.",
        "limit": "Mund te ndikohet nga shkalla e karakteristikave, zhurma dhe zgjedhja e K; parashikimi mund te ngadalesohet me shume te dhena.",
    },
    "OneR": {
        "what": "OneR krijon nje rregull klasifikimi duke perdorur vetem nje karakteristike.",
        "how": "Karakteristika ndahet ne intervale; per secilin interval mesohet klasa me e zakonshme. Ne kete projekt karakteristika zgjidhet me Stratified 5-Fold CV sipas F1-macro.",
        "strength": "Rregullat jane te lehta per t'u interpretuar dhe shpjeguar.",
        "limit": "Perdor vetem nje karakteristike dhe mund te humbase informacionin qe gjendet ne karakteristikat e tjera.",
    },
    "Gaussian Naive Bayes": {
        "what": "Klasifikues probabilistik qe perdor Teoremen e Bayes-it dhe modelon karakteristikat numerike me shperndarje Gaussiane.",
        "how": "Vlereson probabilitetin e seciles klase duke kombinuar probabilitetet e karakteristikave, nen supozimin e pavaresise kushtore.",
        "strength": "I shpejte, relativisht i thjeshte dhe jep probabilitete per klasat.",
        "limit": "Supozimi i pavaresise mund te mos jete realist kur karakteristikat jane te korreluara.",
    },
    "Decision Tree": {
        "what": "Peme vendimmarrjeje qe ndan te dhenat me pyetje mbi karakteristikat.",
        "how": "Ne cdo nyje zgjedh nje kusht qe ndan mostrat; deget vazhdojne deri te nje vendim ne gjethe. Parametrat zgjidhen me GridSearchCV dhe Stratified 5-Fold CV.",
        "strength": "Mund te interpretohet si nje seri rregullash dhe nuk kerkon standardizim te karakteristikave.",
        "limit": "Pema e thelle mund te mbipershtatet me te dhenat e trajnimit.",
    },
    "Random Forest": {
        "what": "Metode ansambli qe kombinon shume peme vendimmarrjeje.",
        "how": "Pemet trajnohen me mostra dhe karakteristika te ndryshme; parashikimet kombinohen me votim. Hiperparametrat zgjidhen me GridSearchCV.",
        "strength": "Zakonisht eshte me stabile se nje peme e vetme dhe kap marredhenie komplekse.",
        "limit": "Me pak i interpretueshem se nje peme e vetme dhe mund te kerkoje me shume kohe e burime.",
    },
}


def describe_feature(column_name):
    """Kthen pershkrimin e karakteristikes baze dhe formes se matjes."""
    for suffix, suffix_description in SUFFIXES.items():
        marker = "_" + suffix
        if column_name.endswith(marker):
            base = column_name[:-len(marker)]
            if base in FEATURE_BASES:
                return {
                    "name": column_name.replace("_", " "),
                    "base": FEATURE_BASES[base],
                    "variant": suffix_description,
                }
    raise ValueError(f"Karakteristike e panjohur: {column_name}")


def all_feature_descriptions(columns):
    """Krijon pershkrime per kolonat e dhena, pa perfshire ID ose diagnozen."""
    return [describe_feature(name) for name in columns]
