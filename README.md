# Breast Cancer Wisconsin (Diagnostic) – Klasifikimi me Machine Learning

## Qëllimi
Projekt akademik që krahason algoritmet e klasifikimit për të dalluar diagnozat beninje (B) dhe malinje (M), duke përdorur dataset-in Breast Cancer Wisconsin (Diagnostic).

> **Kufizim i rëndësishëm:** Ky projekt është demonstrim akademik. Nuk është pajisje mjekësore dhe rezultatet nuk duhet të përdoren për diagnozë apo vendime klinike.

## Dataset-i
Burimi: [UCI Machine Learning Repository – Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), DOI [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).

- 569 mostra: 357 beninje (B), 212 malinje (M).
- 30 karakteristika numerike dhe dy kolona identifikuese/objektive (ID, Diagnosis).
- Kontrollohen dimensionet e pritura (569 × 32), vlerat që mungojnë, etiketat e diagnozës dhe ID-të e përsëritura.
- Matjet përshkruajnë bërthamat qelizore nga imazhe të digjitalizuara të FNA.
- ID hiqet nga hyrjet; Diagnosis përdoret si objektiv.
- Ndarja është 80% Train / 20% Test me `stratify=y` dhe `random_state=42`.

## Algoritmet
Katër algoritmet e detyrueshme ruhen dhe ekzekutohen në çdo eksperiment:

1. **KNN** – standardizon karakteristikat me StandardScaler. Zgjedh K (numrat tek 1–31) me Stratified 5-Fold Cross Validation dhe F1-macro.
2. **OneR** – përdor një karakteristikë të vetme, e ndan në intervale me KBinsDiscretizer dhe mëson klasën shumicë për secilin interval. Karakteristika zgjidhet me Stratified 5-Fold CV sipas F1-macro; Recall(M) raportohet gjithashtu. Discretizer-i përshtatet vetëm brenda fold-it të trajnimit, për të shmangur data leakage.
3. **Gaussian Naive Bayes** – klasifikues probabilistik i bazuar në teoremën e Bayes-it, me supozimin e pavarësisë kushtore dhe shpërndarjes Gaussian të karakteristikave. Vlerësohet me Stratified 5-Fold CV përmes F1-macro; korrelacioni mes karakteristikave mund ta dobësojë supozimin e pavarësisë.
4. **Decision Tree** – hiperparametrat `criterion`, `max_depth`, `min_samples_leaf` dhe `class_weight` optimizohen me GridSearchCV, Stratified 5-Fold CV dhe F1-macro. Test set nuk përdoret për optimizim. Pema finale ruhet si figurë.

**Random Forest është algoritëm shtesë**, jo zëvendësim i katër algoritmeve të mësipërme. Ai përdor GridSearchCV me Stratified 5-Fold CV në Train set dhe raporton rëndësinë e karakteristikave. Rëndësia e bazuar në impurity është tregues i dobisë brenda modelit, jo provë shkakësie; karakteristikat e korreluara mund ta ndajnë rëndësinë mes tyre.

## Metodologjia dhe parandalimi i data leakage
- Ndarja Train/Test bëhet para trajnimit.
- Çdo optimizim dhe përzgjedhje hiperparametrash kryhet vetëm në Train set.
- KNN, OneR, Naive Bayes, Decision Tree dhe Random Forest raportojnë F1-macro nga Stratified 5-Fold CV në Train set. Për KNN, Decision Tree dhe Random Forest zgjidhen konfigurime; Naive Bayes raporton një vlerësim CV pa tuning.
- Për OneR, discretizer-i përshtatet brenda secilit fold. Krahasohen veçmas përzgjedhja sipas F1-macro dhe sipas Recall(M); rezultati kryesor në tabelën e pesë algoritmeve mbetet ai i zgjedhur me F1-macro. Në rast barazimi të rezultatit CV, ruhet karakteristika e parë sipas rendit të kolonave. CSV-ja `oner_selection_comparison.csv` raporton veçmas mesataret dhe devijimet standarde të F1-macro, Recall(B) dhe Recall(M), si dhe Accuracy, Recall(M), FP dhe FN në Test.
- Për Decision Tree krahasohen `gini` dhe `entropy`, thellësi të ndryshme, `min_samples_leaf` dhe `class_weight`.
- StratifiedKFold ruan përafërsisht raportin e klasave në secilin fold.
- Test set përdoret vetëm për vlerësimin përfundimtar.
- Rezultatet janë të riprodhueshme përmes seed-it 42.

## Metrikat dhe analiza e gabimeve
Raportohen Accuracy, Precision, Recall dhe F1 për klasat B dhe M, Macro F1 dhe matrica e konfuzionit.

Në veçanti:
- **False Negative (FN):** mostra është realisht malinje (M), por parashikohet si beninje (B). Ky gabim kërkon vëmendje të veçantë.
- **False Positive (FP):** mostra është realisht beninje (B), por parashikohet si malinje (M).
- Recall(M) tregon sa nga rastet reale malinje identifikohen; duhet interpretuar bashkë me Precision(M), F1 dhe numrin e FN-ve.

Skedari `results/false_negative_malignant.csv` liston çdo FN veçmas për algoritëm. Ai nuk është thjesht numër total i mostrave unike: e njëjta mostër mund të shfaqet për më shumë se një model. `results/misclassified_samples.csv` mundëson krahasimin e modeleve në të njëjtat mostra dhe identifikimin e gabimeve të përbashkëta.

## Analiza statistikore dhe grafikët
Ekzekutimi krijon:
- Statistika përshkruese të 30 karakteristikave; mesatare, medianë dhe devijim standard sipas diagnozës.
- Rezultatet e kërkimit të hiperparametrave të Decision Tree në `decision_tree_cv_results.csv`.
- Shpërndarjen e klasave B/M.
- Boxplot për Radius_Mean, Area_Mean, Concave_Points_Mean dhe Perimeter_Worst sipas diagnozës.
- Matricën e korrelacionit të 30 karakteristikave.
- Krahasimin e Accuracy, Macro F1 dhe metrikave të klasës M.
- Rregullat e OneR, krahasimin e dy kritereve të përzgjedhjes (me mesatare/devijim standard CV dhe gabimet FP/FN në Test) dhe pemën e Decision Tree.
- Confusion Matrix për secilin algoritëm dhe rëndësinë e karakteristikave të Random Forest.

## Struktura kryesore
```
Hyrje-ne-AI/
├── dataset/
│   ├── wdbc.data
│   └── wdbc.names
├── models/
│   ├── knn.py
│   ├── oner.py
│   ├── naive_bayes.py
│   ├── decision_tree.py
│   └── random_forest.py
├── utils/
│   ├── results.py
│   └── prediction.py
├── results/
│   ├── metrics.csv
│   ├── descriptive_statistics.csv
│   ├── class_means.csv
│   ├── class_descriptive_statistics.csv
│   ├── oner_selection_comparison.csv
│   ├── decision_tree_cv_results.csv
│   ├── common_error_patterns.csv
│   ├── false_negative_malignant.csv
│   ├── misclassified_samples.csv
│   ├── confusion_matrices/
│   └── history/
├── app.py                 # Nderfaqja interaktive Streamlit
├── main.py
└── requirements.txt
```

## Instalimi dhe ekzekutimi
Kërkohet Python 3.10 ose më i ri.

Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py

# Nderfaqja interaktive
streamlit run app.py
```

Nëse aktivizimi i ambientit virtual bllokohet:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

Ekzekuto komandat nga folderi kryesor i projektit. Skedarët e gjeneruar ruhen në `results/`; çdo ekzekutim arkivohet veçmas në `results/history/`.

## Nderfaqja interaktive

Aplikacioni Streamlit hapet me `streamlit run app.py`. Dashboard-i ka seksione për përmbledhjen, mësimin dhe kuptimin e temës, eksplorimin e dataset-it, krahasimin e modeleve, laboratorin e testimit dhe analizën e gabimeve.

Seksioni **Mëso dhe kupto** shpjegon dallimin mes tumoreve beninje dhe malinje, pesë algoritmet e projektit dhe të 30 karakteristikat numerike. Çdo karakteristikë shpjegohet sipas kuptimit të saj bazë dhe formës Mean, SE ose Worst. Grafikët ekzistues të analizës dhe krahasimit shoqërohen me udhëzime për interpretim; nuk shtohen grafikë të panevojshëm.

Në **Laboratorin e testimit** ka dy mënyra. Në mënyrën **Mostër nga dataset-i**, përdoruesi zgjedh një ID nga Test Set ose një mostër rastësisht; të 30 karakteristikat plotësohen automatikisht dhe pesë modelet japin parashikimet e tyre. Pas testimit shfaqet etiketa reale dhe nëse secili model e klasifikoi saktë. Mostrat merren nga ndarja me `stratify=y` dhe `random_state=42`.

Në mënyrën **Rast i ri – fut vlerat manualisht**, përdoruesi mund të plotësojë vetë të 30 karakteristikat numerike. Formulari kontrollon që të gjitha vlerat të jenë numerike, të fundme dhe jo-negative, pastaj ekzekuton të njëjtat pesë modele. Për rastin e ri shfaqen vetëm parashikimet; nuk raportohet saktësi, sepse nuk ka etiketë reale të konfirmuar. Vlerat duhet të jenë matje të nxjerra me të njëjtën metodologji FNA si dataset-i, jo vlera të hamendësuara.

Këto 30 karakteristika janë matje të bërthamave qelizore të nxjerra nga imazhe FNA; nuk janë të dhëna rutinë si mosha apo simptomat. Aplikacioni nuk mbledh emra ose identifikues dhe nuk ruan vlerat e mostrës në databazë. Ai është demonstrim akademik, jo mjet klinik ose diagnostikues.

## Testimi automatik dhe kontrolli i cilësisë

Testet në `tests/` kontrollojnë integritetin e dataset-it, vlerat numerike, rregullat OneR (përfshirë intervalet e panjohura), llogaritjen e FP/FN dhe ruajtjen e raporteve.

Për t'i ekzekutuar lokalisht:

```powershell
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q
```

GitHub Actions ekzekuton testet dhe eksperimentin e plotë në Python 3.10, 3.11 dhe 3.12, si për commit-et në `main`, ashtu edhe për pull request-et drejt `main`. Në fund kontrollon që raportet dhe grafikët kryesorë janë krijuar.

## Riprodhueshmëria dhe interpretimi

Skedari `results/experiment_metadata.json` regjistron versionet e Python dhe bibliotekave, madhësinë e dataset-it, shpërndarjen e klasave, ndarjen Train/Test dhe seed-in e përdorur. Historiku i ekzekutimeve ruhet lokalisht në `results/history/`; ai përjashtohet nga commit-et e ardhshme për të shmangur rritjen e panevojshme të repository-t.

Rezultatet e CV-së përdoren për përzgjedhjen e parametrave/karakteristikave në Train set, ndërsa Test set përdoret për vlerësimin përfundimtar. Për OneR, rezultati CV i karakteristikës së zgjedhur është rezultat përzgjedhjeje dhe mund të jetë optimist, sepse maksimumi zgjidhet mes 30 karakteristikave; nuk duhet interpretuar si vlerësim plotësisht i pavarur i përgjithësimit. Për vlerësim të paanshëm të procesit të përzgjedhjes nevojitet nested cross-validation. Meqë bëhet fjalë për një ndarje të vetme Train/Test dhe dataset relativisht të vogël, rezultatet nuk garantojnë të njëjtën performancë në të dhëna të reja. Për vlerësim më të avancuar mund të përdoret nested cross-validation ose përsëritje e ndarjeve.

## Citimi i dataset-it
Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
