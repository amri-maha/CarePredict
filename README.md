# CarePredict
exploiter les données hospitalières à l'aide de techniques de Machine Learning afin d'analyser les profils des patients, prédire le risque de réadmission et identifier les patients nécessitant un suivi prioritaire


# Modèle CarePredict : mode d'emploi

- **Modèle** : LightGBM réglé. ROC-AUC test 0,66, PR-AUC test 0,181 (taux de base 9 %).
- **Utilisation** : **from src.predict import predict_risk** puis **predict_risk({"number_inpatient": 2, ...})**.
- **Champs absents** : remplacés par une valeur par défaut **(model/schema.json)**.
- **Niveaux** : faible (< 0,45), moyen (0,45 à 0,60), élevé (≥ 0,60).
  Taux de réadmission observés sur le test : 5,4 % / 9,8 % / 19,7 %.

## Pièges pour l'interface
- Le score n'est pas une probabilité : afficher le niveau de risque, pas « x % de chances ».
- **ag**e est numérique (milieu de la tranche : 5, 15, ..., 95), pas une tranche en texte.
- **admission_type_id**, **admission_source_id**, **discharge_disposition_id** sont des catégories (texte).
  Les choix possibles sont dans **schema.json** > **options**.
- Ce n'est pas un outil de diagnostic : c'est une aide à la priorisation du suivi.

## Limites
Données de 1999-2008 (hôpitaux américains), signal modeste, précision basse (environ 20 % au niveau élevé).