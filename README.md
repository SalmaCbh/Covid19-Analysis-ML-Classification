# 🦠 Covid-19 Analysis & ML Classification

Projet en deux parties combinant **analyse exploratoire de données Covid-19** (Pandas, Matplotlib) et **classification supervisée** avec gestion du déséquilibre de classes (Scikit-learn, Imbalanced-learn).

## 📌 Partie 1 — Analyse de l'évolution Covid-19

### Objectif
Analyser l'évolution des cas confirmés de Covid-19 dans le monde du 22 janvier au 30 avril 2020.

### Dataset
- **266 lignes** (pays/régions) × **104 colonnes** (coordonnées + 100 dates)
- Après nettoyage : suppression de `Lat` et `Long`, agrégation par pays → **187 pays**, 100 dates

### Analyses réalisées

| Analyse | Méthode | Résultat clé |
|---------|---------|--------------|
| Évolution par pays | `.loc['China'].plot()` | Croissance exponentielle → stabilisation mi-février |
| Comparaison Chine vs France | Superposition `.plot()` | La Chine se stabilise avant la France ; la France progresse plus vite sans stabilisation |
| Nouveaux cas quotidiens | `.diff()` | Transformation des cas cumulés en variation journalière |
| Pic d'augmentation (Chine) | `.diff().max()` / `.idxmax()` | **15 136 nouveaux cas le 13/02/2020** (changement de méthode de comptage) |

### Visualisations
- Courbe d'évolution des cas cumulés (Chine)
- Comparaison Chine vs France
- Graphique des nouveaux cas quotidiens (`.diff()`)
- Zoom sur les 3 premiers jours de l'épidémie

---

## 📌 Partie 2 — Classification automatique

### Partie 2.1 — Gestion du déséquilibre de classes
> Cette partie utilise des données générées avec `make_classification` (Scikit-learn), et non les données Covid.

#### Problème
Avec une distribution déséquilibrée (95 % / 5 %), le modèle prédit systématiquement la classe majoritaire → accuracy élevée mais **recall quasi nul** sur la classe rare.

#### 3 solutions implémentées

| Solution | Principe | Distribution résultante |
|----------|----------|------------------------|
| `class_weight='balanced'` | Pondération automatique des classes | Inchangée (947/53) |
| **SMOTE** (sur-échantillonnage) | Génération synthétique par interpolation | 947 / 947 |
| **RandomUnderSampler** | Suppression aléatoire de la classe majoritaire | 53 / 53 |

#### Résultats
- `class_weight='balanced'` : recall 0.85 sur la classe rare, mais precision 0.26 (compromis acceptable)
- SMOTE : meilleur équilibre global (precision ≈ recall ≈ 0.88)
- RandomUnderSampler : équilibré mais perte de données

### Partie 2.2 — Comparaison de 4 algorithmes

4 modèles entraînés sur un split 80/20 :

| Modèle | Accuracy | Precision | Recall | F1-Score |
|--------|----------|-----------|--------|----------|
| Logistic Regression | 83.0 % | 86.7 % | 82.0 % | 0.843 |
| Decision Tree | 84.0 % | 86.9 % | 83.8 % | 0.853 |
| **Random Forest** | **88.0 %** | **91.4 %** | **86.5 %** | **0.889** |
| SVM | 83.0 % | 89.7 % | 78.4 % | 0.837 |

> **Conclusion** : le Random Forest surpasse les autres modèles sur tous les critères grâce à sa nature d'ensemble (agrégation de plusieurs arbres de décision).

---

## 🛠️ Stack technique

- **Python 3** : Pandas, NumPy, Matplotlib, Seaborn
- **Scikit-learn** : LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, SVC
- **Imbalanced-learn** : SMOTE, RandomUnderSampler
- **Jupyter Notebook**

## 📂 Structure du projet

```
Covid19-Analysis-ML-Classification/
├── README.md
├── notebooks/
│   └── Projet_Covid_ML.ipynb
├── data/
│   └── Corona_Data_Set.csv
└── images/
    ├── china_evolution.png
    ├── china_vs_france.png
    ├── daily_new_cases.png
    └── model_comparison.png
```

## 🚀 Lancer le projet

```bash
git clone https://github.com/SalmaCbh/Covid19-Analysis-ML-Classification.git
cd Covid19-Analysis-ML-Classification
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
jupyter notebook notebooks/
```

## 👤 Auteur

**Salma Chebihi** 

---
*Projet réalisé dans le cadre du module Framework de Machine Learning : Scikit-learn — Master 1 ESIS, 2025-2026*
