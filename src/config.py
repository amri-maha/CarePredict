# --- Chemins ---
RAW_DATA_PATH = "data/raw/diabetic_data.csv"
CLEAN_DATA_PATH = "data/processed/clean_data.csv"
SCORED_PATH = "data/processed/patients_scored.csv"
MODEL_PATH = "model/model.joblib"
METRICS_PATH = "model/metrics.json"

# --- Cible ---
TARGET = "readmitted_30d"   # 1 si readmitted == "<30", sinon 0

# --- Colonnes saisies dans le formulaire (à ajuster après la modélisation) ---
INPUT_COLUMNS = [
    "age",                 # tranche, ex. "[70-80)"
    "gender",
    "time_in_hospital",    # jours
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "diag_1",              # diagnostic principal (code CIM-9)
    "A1Cresult",
    "insulin",
    "change",
    "diabetesMed",
]

# --- Sortie de predict_risk(patient: dict) ---
# {"probability": float entre 0 et 1, "level": "faible" | "moyen" | "eleve"}
RISK_LEVELS = ["faible", "moyen", "eleve"]

# Seuils provisoires : à recalibrer une fois le modèle choisi,
# car les probabilités dépendent de la gestion du déséquilibre.
RISK_THRESHOLDS = {"moyen": 0.10, "eleve": 0.20}