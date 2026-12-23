# Données du projet CarePredict

Ce dossier contient les données utilisées pour le développement du projet CarePredict, qui vise à prédire le risque de réadmission précoce des patients diabétiques.

## 1. Structure du dossier

```text
data/
├── raw/
│   ├── diabetic_data.csv
│   └── IDs_mapping.csv
│
├── processed/
│   ├── clean_data.csv
│   └── patients_scored.csv
│
└── README.md
```

## 2. Données brutes (`raw/`)

Les données proviennent du jeu de données **Diabetes 130-US Hospitals for Years 1999-2008**, disponible sur UCI Machine Learning Repository.

- `diabetic_data.csv` : données hospitalières initiales contenant environ 101 766 séjours et 50 variables.
- `IDs_mapping.csv` : fichier de correspondance permettant d'interpréter certains identifiants numériques, notamment les types d'admission, les destinations de sortie et les sources d'admission.

Source : https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008

## 3. Données traitées (`processed/`)

### `clean_data.csv`

Contient les données après les opérations de préparation et de nettoyage réalisées dans le projet.

Ces opérations sont notamment destinées à préparer les variables pour l'analyse et l'entraînement des modèles.

### `patients_scored.csv`

Contient les 69 987 patients/séjours conservés dans le jeu de données traité, avec les scores et les niveaux de risque calculés par le modèle.

Ce fichier permet d'identifier les patients nécessitant une attention prioritaire.

## 4. Variable cible

La variable cible utilisée est `readmitted_30d` :

- `1` : réadmission dans les 30 jours (`readmitted == "<30"`).
- `0` : absence de réadmission dans les 30 jours.

## 5. Remarque

Les données brutes sont conservées séparément des données traitées afin de préserver la source originale et de faciliter la reproductibilité des étapes de préparation.