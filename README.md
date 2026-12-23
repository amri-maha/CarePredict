# CarePredict

**Exploiter les données hospitalières à l'aide de techniques de Machine Learning afin d'analyser les profils des patients, prédire le risque de réadmission et identifier les patients nécessitant un suivi prioritaire.**

## 1. Présentation du projet

CarePredict est un projet de Machine Learning basé sur les données hospitalières des patients diabétiques. Il vise à anticiper les réadmissions dans les 30 jours suivant une sortie d'hospitalisation.

L'objectif est de fournir un outil d'aide à la décision permettant d'identifier les patients présentant un risque élevé et de faciliter la priorisation du suivi médical.

## 2. Jeu de données

Le projet utilise le jeu de données **Diabetes 130-US Hospitals for Years 1999-2008**, issu de UCI Machine Learning Repository.

- 101 766 séjours hospitaliers environ.
- 50 variables initiales.
- Données collectées auprès de 130 hôpitaux américains.

Source : https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008

## 3. Objectifs

- Explorer et analyser les données hospitalières.
- Nettoyer et préparer les données.
- Analyser les profils des patients.
- Entraîner et comparer des modèles de Machine Learning.
- Prédire le risque de réadmission à 30 jours.
- Identifier les patients nécessitant un suivi prioritaire.
- Interpréter les résultats du modèle.

## 4. Technologies utilisées

- Python
- Pandas et NumPy
- Scikit-learn
- LightGBM et XGBoost
- Imbalanced-learn
- Joblib
- Pytest
- Matplotlib et Seaborn
- SHAP

## 5. Structure du projet

```text
CarePredict/
├── app.py                          
├── pages/
│   ├── 1_Prediction.py             
│   ├── 2_Patients_prioritaires.py  
│   └── 3_Profils.py                
├── data/
│   ├── raw/
│   │   ├── diabetic_data.csv
│   │   └── IDS_mapping.csv
│   ├── processed/
│   │   ├── clean_data.csv
│   │   ├── patients_scored.csv
│   │   ├── clusters.csv
│   │   └── profils_clusters.csv
│   └── README.md
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 01b_profils_clustering.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_modeling.ipynb
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── predict.py
│   └── explain.py
├── model/
│   ├── train.py
│   ├── model.joblib
│   ├── metrics.json
│   └── schema.json
├── reports/
│   └── figures/
├── tests/
│   └── test_predict.py
├── requirements.txt
├── .gitignore
└── README.md
```



## 6. Installation

Créer et activer l'environnement virtuel :

```bash
python -m venv .venv
source .venv/Scripts/activate
```
Installer les dépendances :

```bash
pip install -r requirements.txt
```
## 7. Modèle et prédiction

Le modèle final est un pipeline Scikit-learn intégrant un prétraitement des variables numériques et catégorielles, suivi d'un classifieur LightGBM.

Les fichiers du modèle sont disponibles dans le dossier `model/` :

- `model.joblib` : modèle entraîné.
- `metrics.json` : métriques et seuils de risque.
- `schema.json` : structure des variables et valeurs par défaut.

La fonction `predict_risk()` du fichier `src/predict.py` permet d'obtenir un score et un niveau de risque pour un patient.

Les niveaux retournés sont :

- `faible`
- `moyen`
- `eleve`

## 8. Tests

Exécuter les tests automatisés :

```bash
python -m pytest -v
```

Dernier résultat obtenu : **11 tests réussis**.

## 9. Organisation du projet

Le travail est réparti en deux parties :

- **Data Science / Machine Learning :** exploration, prétraitement, entraînement, évaluation, prédiction et tests.
- **Application et analyse :** analyse des profils patients, interprétation des résultats et développement de l'interface utilisateur.

## 10. Avertissement

CarePredict est un projet académique. Les prédictions sont expérimentales et ne remplacent pas le jugement d'un professionnel de santé.
