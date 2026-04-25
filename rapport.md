# TP ML — Classification

## Rapport de travail sur `classification_main.ipynb`

---

## 1. Correction du preprocessing : suppression de `case_id`

La colonne `case_id` est un **identifiant unique** (25 480 valeurs uniques = 25 480 lignes). Elle n'a aucun pouvoir prédictif et doit être retirée avant l'encodage.

**Diagnostic :** `data.nunique()` montre que `case_id` a autant de valeurs uniques que de lignes :

![data.nunique() — case_id a 25480 valeurs uniques](capture/removecaseid.png)

**Si non corrigé :** `pd.get_dummies()` crée ~25 480 colonnes inutiles → overfitting, aucune généralisation, explosion mémoire.

**Correction :**
```python
# Avant : X = data.drop(["case_status"], axis=1)
# Après :
X = data.drop(["case_status", "case_id"], axis=1)
```

**Résultat :** `X.shape` passe de `(25480, 25500)` à `(25480, 21)` 

---

## 2. Dataset EasyVisa

- **25 480 lignes**, aucune valeur manquante
- **Target :** `case_status` → Certified (66.8%) / Denied (33.2%)
- **10 features :** 3 numériques (`no_of_employees`, `yr_of_estab`, `prevailing_wage`) + 7 catégorielles

---

## 3. Modèles implémentés et comparaison

### 3.1 Logistic Regression

**Modèle :** `LogisticRegression(max_iter=1000, random_state=1)` de scikit-learn.

**Principe :** Modélise la probabilité P(y=1|X) via la fonction sigmoïde appliquée à une combinaison linéaire des features. Simple, rapide, interprétable.

> **Note :** La régression logistique est sensible à l'échelle des features. Sans normalisation (`StandardScaler`), le modèle prédisait 100% des cas comme "Certified" car `prevailing_wage` (2–319 210) domine les features binaires (0–1). Après normalisation, le modèle fonctionne correctement.

**Résultats sur le jeu de validation (6 879 échantillons) :**

![Logistic Regression](capture/rl.png)


**Matrice de confusion :**

![Logistic Regression — Confusion Matrix](capture/rlmtx.png)

**Analyse :**

Le modèle atteint une **accuracy de 73.48%**, ce qui signifie qu'il classe correctement environ 3 demandes sur 4. En regardant la matrice de confusion de plus près :

- **Pour la classe "Certified"** : le recall est de 0.8785, ce qui signifie que parmi les 4 594 demandes réellement certifiées, le modèle en identifie correctement 4 036 (87.85%). C'est un bon résultat.
- **Pour la classe "Denied"** : le recall n'est que de 0.45, ce qui signifie que parmi les 2 285 demandes réellement refusées, le modèle n'en détecte que 1 019 (44.6%). Les 1 266 restantes sont classées à tort comme "Certified" (faux positifs).

Ce déséquilibre dans les performances s'explique par la nature **linéaire** du modèle : la régression logistique trace une frontière de décision linéaire dans l'espace des features, ce qui limite sa capacité à capturer des relations complexes ou non-linéaires entre les variables. De plus, le **déséquilibre des classes** (66.8% vs 33.2%) pousse le modèle à favoriser la classe majoritaire "Certified".

---

### 3.2 Naive Bayes Gaussien

**Modèle :** `GaussianNB()` de scikit-learn.

**Principe :** Applique le théorème de Bayes en supposant que chaque feature suit une loi normale (gaussienne) dans chaque classe, et que les features sont indépendantes entre elles.

**Résultats sur le jeu de validation (6 879 échantillons) :**

![Naive Bayes Gaussien ](capture/naive.png)

**Matrice de confusion :**

![Naive Bayes Gaussien — Confusion Matrix](capture/naivemtrx.png)

**Analyse :**

Le modèle prédit **100% des cas comme "Certified"** : la matrice de confusion montre 0 prédiction "Denied". L'accuracy obtenue (0.6678) correspond exactement à la proportion de la classe majoritaire dans les données (66.8%), ce qui confirme que le modèle **n'a appris aucun pattern discriminant** — il se contente de prédire systématiquement la classe la plus fréquente.

Les performances médiocres s'expliquent par plusieurs facteurs :

- **Violation de l'hypothèse gaussienne** : sur 21 features, 18 sont binaires (issues du one-hot encoding, valeurs 0 ou 1). GaussianNB suppose que chaque feature suit une distribution normale (courbe en cloche), ce qui n'est absolument pas le cas pour des variables binaires.
- **Violation de l'indépendance conditionnelle** : le modèle suppose que les features sont indépendantes les unes des autres sachant la classe. En réalité, des features comme `continent` et `region_of_employment` sont corrélées.
- **Déséquilibre des classes** : avec 66.8% de "Certified", les priors bayésiens favorisent fortement cette classe, et les vraisemblances mal estimées (à cause des hypothèses violées) ne permettent pas de compenser.

---

### 3.3 Bagging Classifier

**Modèle :** `BaggingClassifier(n_estimators=100, random_state=1)` de scikit-learn.

**Principe :** Le Bagging (Bootstrap Aggregating) entraîne **100 arbres de décision** sur des sous-échantillons aléatoires (tirés avec remise) des données d'entraînement, puis combine leurs prédictions par **vote majoritaire**. L'objectif est de réduire la variance et limiter l'overfitting.

**Résultats sur le jeu de validation (6 879 échantillons) :**

![Bagging Classifier](capture/bag.png)

**Matrice de confusion :**

![Bagging Classifier — Confusion Matrix](capture/bagmtrx.png)

**Analyse :**

Le Bagging atteint une **accuracy de 71.29%**. En analysant la matrice de confusion, on observe un comportement **relativement équilibré** entre les deux classes :

- **Pour la classe "Denied"** : le recall est de 0.67, soit 1 134 cas correctement identifiés sur 2 285. Le modèle parvient à détecter environ deux tiers des demandes refusées.
- **Pour la classe "Certified"** : le recall est de 0.74 (3 809 / 4 594). Cependant, 785 cas certifiés sont classés à tort comme "Denied" (faux négatifs).
- **La precision** est de 0.8156 : quand le modèle prédit "Certified", il a raison dans plus de 8 cas sur 10.

Le Bagging, grâce à l'agrégation de 100 arbres de décision, capture des **relations non-linéaires** entre les features. L'agrégation par vote majoritaire réduit la variance des prédictions, mais le modèle reste limité par le pouvoir discriminant des features disponibles.

---

### 3.4 Random Forest

**Modèle :** `RandomForestClassifier(n_estimators=100, random_state=1)` de scikit-learn.

**Principe :** Amélioration du Bagging — entraîne aussi 100 arbres de décision, mais à chaque split, seul un **sous-ensemble aléatoire de features** ($\sqrt{d}$ par défaut) est considéré. Cela décorrèle les arbres et améliore la généralisation.

**Résultats sur le jeu de validation (6 879 échantillons) :**

![Random Forest](capture/rf.png)

**Matrice de confusion :**

![Random Forest — Confusion Matrix](capture/rfmtrx.png)

**Analyse :**

Le Random Forest atteint une **accuracy de 71.94%**. La matrice de confusion montre :

- **Pour la classe "Denied"** : le recall est de 0.63 (1 431 / 2 285). Le modèle identifie presque deux tiers des demandes refusées.
- **Pour la classe "Certified"** : le recall est de 0.77 (3 518 / 4 594). Toutefois, 1 076 cas certifiés sont classés à tort comme "Denied".
- **La precision** (0.8047) confirme que lorsque le modèle prédit "Certified", il est fiable à 80%.

La sélection aléatoire de features à chaque split permet de **décorréler** les arbres entre eux, rendant le vote majoritaire plus robuste. Cependant, avec seulement 21 features, l'effet de cette diversification reste limité.

---

### 3.5 AdaBoost Classifier

**Modèle :** `AdaBoostClassifier(n_estimators=100, random_state=1)` de scikit-learn.

**Principe :** AdaBoost (Adaptive Boosting) entraîne **séquentiellement** 100 classifieurs faibles (stumps = arbres à 1 niveau). À chaque itération, les échantillons mal classés reçoivent un **poids plus élevé**, forçant le modèle suivant à se concentrer sur les cas difficiles. La prédiction finale est un vote pondéré par la précision de chaque classifieur.

**Résultats sur le jeu de validation (6 879 échantillons) :**

![AdaBoost Classifier](capture/ada.png)

**Matrice de confusion :**

![AdaBoost — Confusion Matrix](capture/adamtrx.png)

**Analyse :**

Le modèle atteint une **accuracy de 73.32%**. La matrice de confusion montre :

- **Pour la classe "Certified"** : le recall est de 0.8853, soit 4 067 cas correctement identifiés sur 4 594. Le modèle détecte très bien les demandes certifiées.
- **Pour la classe "Denied"** : le recall est de 0.4276, soit seulement 977 cas correctement identifiés sur 2 285. Plus de la moitié des demandes refusées (1 308) sont classées à tort comme "Certified".
- **La precision** pour "Certified" est de 0.7567 : parmi les prédictions "Certified", environ 24% sont en réalité des "Denied".

Malgré le mécanisme de boosting qui concentre l'apprentissage sur les erreurs, le modèle reste biaisé vers la classe majoritaire. Les stumps (arbres à 1 niveau) sont des classifieurs très simples qui ne capturent qu'une seule règle de décision à la fois, ce qui limite leur capacité à distinguer les cas "Denied" dans un espace de features complexe.

---

### Tableau comparatif des modèles

| Modèle | Accuracy | Precision | Recall | F1-score |
|--------|----------|-----------|--------|----------|
| Logistic Regression | 0.7348 | 0.7612 | 0.8785 | 0.8157 |
| Naive Bayes Gaussien | 0.6678 | 0.6678 | 1.0000 | 0.8008 |
| Bagging Classifier | 0.7129 | 0.8156 | 0.7366 | 0.7741 |
| Random Forest | 0.7194 | 0.8047 | 0.7658 | 0.7847 |
| AdaBoost | 0.7332 | 0.7567 | 0.8853 | 0.8160 |
| *(à compléter)* | | | | |
