# Breast Cancer Wisconsin (Diagnostic) – Klasifikimi me Machine Learning

## 1. Qellimi i projektit
Ky projekt demonstron perdorimin dhe krahasimin e algoritmeve te klasifikimit per te parashikuar nese nje mase e gjirit klasifikohet si beninje (B) apo malinje (M), duke perdorur karakteristikat numerike te berthamave qelizore.

**Ky projekt eshte demonstrim akademik dhe nuk eshte mjet per diagnoze mjekesore.** Rezultatet e modelit nuk duhet te perdoren per vendime klinike.

## 2. Burimi dhe pershkrimi i dataset-it
Dataset-i **Breast Cancer Wisconsin (Diagnostic)** merret nga [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), DOI: [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).

- 569 mostra gjithsej.
- 32 kolona ne skedarin origjinal: ID, diagnoza dhe 30 karakteristika numerike.
- 357 mostra beninje (B) dhe 212 mostra malinje (M).
- 30 karakteristikat pershkruajne berthamat e qelizave te nxjerra nga imazhe te digjitalizuara te FNA (fine needle aspirate).
- Dataset-i origjinal nuk ka vlera qe mungojne.

## 3. Karakteristikat
Matjet perfshijne 10 madhesi:
1. Radius – mesatarja e distancave nga qendra deri ne pikat e konturit.
2. Texture – devijimi standard i vlerave ne shkalle gri.
3. Perimeter – perimetri.
4. Area – siperfaqja.
5. Smoothness – ndryshimi lokal i gjatesise se rrezes.
6. Compactness – mase e kompaktësise se konturit.
7. Concavity – ashpersia e pjeseve konkave te konturit.
8. Concave points – numri/ashpersia e pikave konkave te konturit.
9. Symmetry – simetria.
10. Fractal dimension – dimensioni fraktal.

Per secilen madhesi ruhen tri statistika:
- **Mean** – mesatarja.
- **SE** – standard error (gabimi standard).
- **Worst** – mesatarja e tre vlerave me te medha.

Kjo jep 10 × 3 = 30 karakteristika numerike.

## 4. Pergatitja e te dhenave
- Kolona `ID` hiqet sepse eshte identifikues, jo matje biologjike per klasifikim.
- Kolona `Diagnosis` perdoret si objektivi (`y`).
- 30 karakteristikat numerike perdoren si hyrje (`X`).
- Te dhenat ndahen ne 80% Train dhe 20% Test.
- Perdorim `stratify=y` per te ruajtur raportin e klasave ne te dy grupet.
- `random_state=42` siguron ndarje te riprodhueshme.
- Test set ruhet per vleresimin perfundimtar dhe nuk perdoret per zgjedhjen e parametrave.

## 5. Ndarja e punes
### Puna individuale
- **Endrit:** hulumtimi/pershkrimi i dataset-it, analiza fillestare, pergatitja e te dhenave dhe algoritmi KNN.
- **Enes:** implementimi dhe analiza e OneR, Naive Bayes dhe Random Forest.
- **Endrit:** implementimi dhe analiza e Decision Tree.

### Puna e perbashket
- Integrimi i rezultateve te pese algoritmeve.
- Vizualizimet dhe krahasimi perfundimtar.
- Interpretimi i rezultateve, perfundimet dhe prezantimi.

## 6. Algoritmet individuale
### K-Nearest Neighbors (KNN)
KNN klasifikon nje moster duke u bazuar ne klasat e fqinjeve me te afert. Per shkak se perdor distanca, implementimi standardizon karakteristikat me `StandardScaler`. Vlera e K zgjidhet automatikisht duke testuar numrat tek nga 1 deri ne 31 me Stratified 5-Fold Cross Validation dhe F1-macro, vetem ne Train set. Modeli final trajnohet ne te gjithe Train set.

### OneR
OneR krijon rregulla klasifikimi duke perdorur vetem nje karakteristike. Ne kete projekt, `KBinsDiscretizer` me strategjine quantile i ndan vlerat e nje karakteristike ne deri ne pese intervale. Per secilin interval caktohet klasa me e shpeshte ne Train fold. Karakteristika zgjidhet me Stratified 5-Fold CV sipas F1-macro; paralelisht raportohet edhe kriteri Recall(M), sepse zbulimi i rasteve malinje eshte i rendesishem. Discretizer-i pershtatet vetem ne fold-in e trajnimit per te shmangur data leakage.

### Gaussian Naive Bayes
Gaussian Naive Bayes perdor teoremen e Bayes-it dhe modelon vlerat e seciles karakteristike si shperndarje Gaussian brenda seciles klase. Ai supozon pavaresi kushtore te karakteristikave duke pasur parasysh klasen. Ky supozim eshte i thjeshte dhe mund te mos permbushet plotesisht, sidomos kur disa matje jane te korreluara. Algoritmi perdoret si metode probabilistike krahasuese.

### Decision Tree
Decision Tree nderton nje peme vendimmarrjeje duke ndare te dhenat sipas karakteristikave qe ndihmojne ne dallimin e klasave. Ne kete implementim perdoret kriteri Gini dhe `max_depth=4`, qe kufizon thellesine e pemes dhe e ben me te lexueshme. Parametrat jane te percaktuar paraprakisht; ndryshe nga KNN dhe Random Forest, ky version nuk kryen kerkimin e hiperparametrave me Cross Validation. Prandaj rezultati duhet interpretuar si performance e konfigurimit te zgjedhur, jo si konfigurimi optimal i mundshem.

### Random Forest
Random Forest eshte nje metode ansambël qe nderton shume peme vendimmarrjeje dhe kombinon parashikimet e tyre me votim shumice. Secila peme trajnohet ne mostra bootstrap dhe ne ndarjet e nyjeve shqyrton nje nen-bashkesi te rastesisishme te karakteristikave. Kjo e zvogelon varesine nga nje peme e vetme dhe ndihmon ne kontrollimin e overfitting. Ne kete projekt, hiperparametrat zgjidhen me Grid Search dhe Stratified 5-Fold Cross Validation vetem ne Train set, duke perdorur F1-macro. Test set ruhet per vleresimin perfundimtar. Gjithashtu raportohet rendesia e karakteristikave sipas modelit.

## 7. Metrikat e vleresimit
- **Accuracy:** pjesa e parashikimeve te sakta.
- **Precision:** sa nga mostrat e parashikuara ne nje klase i perkasin realisht asaj klase.
- **Recall:** sa nga mostrat reale te nje klase jane identifikuar.
- **F1-score:** mesatarja harmonike e Precision dhe Recall.
- **Macro F1:** mesatarja e F1 per klasat B dhe M me peshe te barabarte.
- **Confusion Matrix:** tregon parashikimet e sakta dhe gabimet per secilen klase.

Ne kete problem duhet kushtuar vemendje e vecante Recall(M), por ai nuk duhet interpretuar i vetem: duhet pare bashke me Precision(M), Macro F1 dhe numrin e gabimeve.

## 8. Struktura e projektit
```
Hyrje-ne-AI/
├── dataset/
│   └── wdbc.data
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
│   ├── confusion_matrices/
│   ├── feature_importance.png
│   ├── misclassified_samples.csv
│   └── history/
│       └── run_YYYY-MM-DD_HH-MM-SS/
├── main.py
├── requirements.txt
└── README.md
```

## 9. Instalimi dhe ekzekutimi
Kerkohet Python 3.10 ose me i ri.

Ne terminal, nga folderi kryesor i projektit:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Nese PowerShell bllokon aktivizimin e ambientit virtual, mund te perdoret:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

Sigurohuni qe skedari `dataset/wdbc.data` ekziston dhe qe komanda ekzekutohet nga folderi kryesor.

Pas çdo ekzekutimi, rezultatet me te fundit perditesohen ne `results/`. Nje kopje e plote e secilit ekzekutim ruhet veçmas ne `results/history/`, me date dhe ore ne emer te folderit. Keshtu rezultatet e vjetra nuk mbishkruhen.

## 10. Citimi i dataset-it
Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
