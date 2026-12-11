# Breast Cancer Wisconsin (Diagnostic) – Klasifikimi me Machine Learning

## Qëllimi
Projekt akademik që krahason algoritmet e klasifikimit për të dalluar diagnozat beninje (B) dhe malinje (M), duke përdorur dataset-in Breast Cancer Wisconsin (Diagnostic).

> **Kufizim i rëndësishëm:** Ky projekt është demonstrim akademik. Nuk është pajisje mjekësore dhe rezultatet nuk duhet të përdoren për diagnozë apo vendime klinike.

## Dataset-i
Burimi: [UCI Machine Learning Repository – Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), DOI [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).

- 569 mostra: 357 beninje (B), 212 malinje (M).
- 30 karakteristika numerike dhe dy kolona identifikuese/objektive (ID, Diagnosis).
- Matjet përshkruajnë bërthamat qelizore nga imazhe të digjitalizuara të FNA.
- ID hiqet nga hyrjet; Diagnosis përdoret si objektiv.
- Ndarja është 80% Train / 20% Test me `stratify=y` dhe `random_state=42`.

## Algoritmet
Katër algoritmet e detyrueshme ruhen dhe ekzekutohen në çdo eksperiment:

1. **KNN** – standardizon karakteristikat me StandardScaler. Zgjedh K (numrat tek 1–31) me Stratified 5-Fold Cross Validation dhe F1-macro.
2. **OneR** – përdor një karakteristikë të vetme, e ndan në intervale me KBinsDiscretizer dhe mëson klasën shumicë për secilin interval. Karakteristika zgjidhet me Stratified 5-Fold CV sipas F1-macro; Recall(M) raportohet gjithashtu. Discretizer-i përshtatet vetëm brenda fold-it të trajnimit, për të shmangur data leakage.
3. **Gaussian Naive Bayes** – klasifikues probabilistik i bazuar në teoremën e Bayes-it, me supozimin e pavarësisë kushtore dhe shpërndarjes Gaussian të karakteristikave.
4. **Decision Tree** – hiperparametrat `criterion`, `max_depth`, `min_samples_leaf` dhe `class_weight` optimizohen me GridSearchCV, Stratified 5-Fold CV dhe F1-macro. Test set nuk përdoret për optimizim. Pema finale ruhet si figurë.

**Random Forest është algoritëm shtesë**, jo zëvendësim i katër algoritmeve të mësipërme. Ai përdor GridSearchCV me Stratified 5-Fold CV në Train set dhe raporton rëndësinë e karakteristikave.

## Metodologjia dhe parandalimi i data leakage
- Ndarja Train/Test bëhet para trajnimit.
- Çdo optimizim dhe përzgjedhje hiperparametrash kryhet vetëm në Train set.
- StratifiedKFold ruan përafërsisht raportin e klasave në secilin fold.
- Test set përdoret vetëm për vlerësimin përfundimtar.
- Rezultatet janë të riprodhueshme përmes seed-it 42.

## Metrikat dhe analiza e gabimeve
Raportohen Accuracy, Precision, Recall dhe F1 për klasat B dhe M, Macro F1 dhe matrica e konfuzionit.

Në veçanti:
- **False Negative (FN):** mostra është realisht malinje (M), por parashikohet si beninje (B). Ky gabim kërkon vëmendje të veçantë.
- **False Positive (FP):** mostra është realisht beninje (B), por parashikohet si malinje (M).
- Recall(M) tregon sa nga rastet reale malinje identifikohen; duhet interpretuar bashkë me Precision(M), F1 dhe numrin e FN-ve.

Skedari `results/false_negative_malignant.csv` liston çdo FN veçmas për algoritëm. Ai nuk është thjesht numër total i mostrave unike: e njëjta mostër mund të shfaqet për më shumë se një model.

## Analiza statistikore dhe grafikët
Ekzekutimi krijon:
- Statistika përshkruese të 30 karakteristikave dhe mesataret sipas diagnozës.
- Shpërndarjen e klasave B/M.
- Boxplot për Radius_Mean dhe Area_Mean sipas diagnozës.
- Matricën e korrelacionit të 30 karakteristikave.
- Krahasimin e Accuracy, Macro F1 dhe metrikave të klasës M.
- Rregullat e OneR dhe pemën e Decision Tree.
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
│   └── results.py
├── results/
│   ├── metrics.csv
│   ├── descriptive_statistics.csv
│   ├── class_means.csv
│   ├── false_negative_malignant.csv
│   ├── misclassified_samples.csv
│   ├── confusion_matrices/
│   └── history/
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
```

Nëse aktivizimi i ambientit virtual bllokohet:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

Ekzekuto komandat nga folderi kryesor i projektit. Skedarët e gjeneruar ruhen në `results/`; çdo ekzekutim arkivohet veçmas në `results/history/`.

## Citimi i dataset-it
Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
