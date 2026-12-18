"""Prédiction du risque de réadmission à 30 jours (CarePredict).

Usage :
    from src.predict import predict_risk
    predict_risk({"age": 72, "number_inpatient": 2})
    # -> {"score": 0.61, "level": "eleve"}

ATTENTION : le score est un score de classement issu de predict_proba d'un
modèle entraîné avec class_weight="balanced". Ce n'est PAS une probabilité
calibrée de réadmission (le taux réel est ~9 %). Il sert à prioriser le suivi,
pas à poser un diagnostic.
"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "model.joblib"
SCHEMA_PATH = ROOT / "model" / "schema.json"
METRICS_PATH = ROOT / "model" / "metrics.json"

LEVELS = ("faible", "moyen", "eleve")


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_thresholds():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))["seuils"]


def _as_category(value):
    """Texte propre : 1 et 1.0 deviennent '1' (les codes du schéma sont des textes)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def build_row(patient):
    """Complète un patient partiel et renvoie un DataFrame de 1 ligne, 43 colonnes ordonnées.

    Les champs absents ou à None prennent la valeur par défaut du schéma.
    Les champs inconnus du schéma sont ignorés.
    """
    schema = load_schema()
    ligne = dict(schema["defauts"])
    ligne.update({k: v for k, v in patient.items()
                  if k in schema["colonnes"] and v is not None})

    X = pd.DataFrame([ligne])[schema["colonnes"]]
    for c in schema["numeriques"]:
        try:
            X[c] = pd.to_numeric(X[c])
        except (ValueError, TypeError) as e:
            raise ValueError(f"Valeur numérique invalide pour '{c}' : {ligne[c]!r}") from e
    for c in schema["categorielles"]:
        X[c] = X[c].map(_as_category)
    return X


def risk_level(score):
    """Niveau de risque selon les seuils de metrics.json (borne basse incluse)."""
    seuils = load_thresholds()
    if score >= seuils["eleve"]:
        return "eleve"
    if score >= seuils["moyen"]:
        return "moyen"
    return "faible"


def predict_risk(patient: dict) -> dict:
    """patient : dict partiel. Retourne {"score": float, "level": "faible"|"moyen"|"eleve"}."""
    X = build_row(patient)
    score = float(load_model().predict_proba(X)[0, 1])
    return {"score": round(score, 4), "level": risk_level(score)}
