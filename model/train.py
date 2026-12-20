"""Entraînement reproductible du modèle CarePredict (reprend notebooks/03_modeling.ipynb).

Ce script ne refait PAS la recherche d'hyperparamètres : il utilise les paramètres
retenus dans le notebook (RandomizedSearchCV, 15 combinaisons, 3 plis, PR-AUC).

Ce qu'il produit :
  model/model.joblib, model/schema.json, model/metrics.json,
  data/processed/patients_scored.csv

Usage (depuis la racine du projet) :
  python model/train.py --check   # écrit dans des dossiers _check, ne touche à rien de validé
  python model/train.py           # écrase les fichiers officiels
"""
import argparse
import json
import platform
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "processed" / "clean_data.csv"

TARGET = "readmitted_30d"
ID_COLS = ["admission_type_id", "admission_source_id", "discharge_disposition_id"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
SEUILS = {"moyen": 0.45, "eleve": 0.60}  # validés dans le notebook 03

LGBM_PARAMS = dict(
    class_weight="balanced", colsample_bytree=0.8, learning_rate=0.05,
    min_child_samples=50, n_estimators=500, num_leaves=7, reg_lambda=5,
    subsample=0.7, subsample_freq=1, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
)

METHODE_SEUILS = (
    "Les seuils 0.45 (moyen) et 0.60 (eleve) ont ete choisis dans le notebook 03 a partir "
    "de predictions hors echantillon (validation croisee a 5 plis) du jeu d'entrainement, "
    "en lisant le compromis recall / precision / part de patients signales. Ils ne sont pas "
    "optimises sur le jeu de test, qui sert seulement a les evaluer."
)
AVERTISSEMENT_SCORE = (
    "Le score est le predict_proba d'un modele entraine avec class_weight='balanced'. "
    "Ce n'est pas une probabilite calibree de readmission (taux reel ~9 %) : "
    "il sert a classer les patients et prioriser le suivi."
)


def load_data(path=CLEAN_PATH):
    df = pd.read_csv(path)
    for c in ID_COLS:  # les codes restent des catégories (texte)
        df[c] = df[c].astype(str)
    return df.drop(columns=TARGET), df[TARGET]


def build_pipeline(num_cols, cat_cols):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("prep", prep), ("clf", LGBMClassifier(**LGBM_PARAMS))])


def make_schema(X, X_train, num_cols, cat_cols):
    """Même contenu que la cellule 40 du notebook 03."""
    return {
        "colonnes": X.columns.tolist(),
        "numeriques": num_cols,
        "categorielles": cat_cols,
        "defauts": {
            **{c: float(X_train[c].median()) for c in num_cols},
            **{c: str(X_train[c].mode()[0]) for c in cat_cols},
        },
        "options": {c: sorted(X[c].astype(str).unique().tolist()) for c in cat_cols},
        "bornes": {c: [float(X[c].min()), float(X[c].max())] for c in num_cols},
    }


def assign_levels(scores):
    return pd.cut(scores, bins=[-np.inf, SEUILS["moyen"], SEUILS["eleve"], np.inf],
                  labels=["faible", "moyen", "eleve"], right=False)


def metrics_at(y, proba, t):
    pred = proba >= t
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "recall": round(float(recall_score(y, pred)), 3),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
        "f2": round(float(fbeta_score(y, pred, beta=2, zero_division=0)), 3),
        "patients_signales_pct": round(float(pred.mean() * 100), 1),
        "matrice_confusion": {"vrais_negatifs": int(tn), "faux_positifs": int(fp),
                              "faux_negatifs": int(fn), "vrais_positifs": int(tp)},
    }


def level_stats(y, scores):
    niveaux = assign_levels(scores)
    out = {}
    for n in ["faible", "moyen", "eleve"]:
        m = np.asarray(niveaux == n)
        out[n] = {"part_patients_pct": round(float(m.mean() * 100), 1),
                  "taux_readmission_pct": round(float(y[m].mean() * 100), 1) if m.any() else None}
    return out


def run(clean_path, model_dir, scored_path):
    X, y = load_data(clean_path)
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    # Séparation stratifiée : le test n'est utilisé qu'à l'évaluation finale
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    pipe = build_pipeline(num_cols, cat_cols)

    # Prédictions hors échantillon du train (le préprocesseur est réajusté dans chaque pli : pas de fuite)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    proba_oof = cross_val_predict(pipe, X_train, y_train, cv=cv5,
                                  method="predict_proba", n_jobs=1)[:, 1]

    pipe.fit(X_train, y_train)
    proba_test = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "modele": "LightGBM",
        "roc_auc_test": round(float(roc_auc_score(y_test, proba_test)), 3),
        "pr_auc_test": round(float(average_precision_score(y_test, proba_test)), 3),
        "roc_auc_oof_train": round(float(roc_auc_score(y_train, proba_oof)), 3),
        "pr_auc_oof_train": round(float(average_precision_score(y_train, proba_oof)), 3),
        "seuils": SEUILS,
        "test_par_seuil": {str(t): metrics_at(y_test, proba_test, t) for t in SEUILS.values()},
        "niveaux_risque_test": level_stats(y_test.to_numpy(), proba_test),
        "tableau_seuils_oof_train": [
            {"seuil": round(float(t), 2), **{k: v for k, v in metrics_at(y_train, proba_oof, t).items()
                                             if k != "matrice_confusion"}}
            for t in np.arange(0.30, 0.71, 0.05)],
        "taille_train": int(len(X_train)), "taille_test": int(len(X_test)),
        "taux_readmission_test_pct": round(float(y_test.mean() * 100), 2),
        "hyperparametres": {k: v for k, v in LGBM_PARAMS.items() if k not in ("n_jobs", "verbose")},
        "methode_seuils": METHODE_SEUILS,
        "avertissement_score": AVERTISSEMENT_SCORE,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "pandas": pd.__version__},
    }

    # Scores de tous les patients : hors échantillon pour le train, prédiction directe pour le test
    scores = pd.Series(index=X.index, dtype=float)
    scores.loc[X_train.index] = proba_oof
    scores.loc[X_test.index] = proba_test
    scored = X.copy()
    scored[TARGET] = y
    scored["score_risque"] = scores.round(4)
    scored["niveau_risque"] = assign_levels(scored["score_risque"])
    scored["jeu"] = "train"
    scored.loc[X_test.index, "jeu"] = "test"
    scored.index.name = "id_patient"  # = position de la ligne dans clean_data.csv

    model_dir, scored_path = Path(model_dir), Path(scored_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    scored_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_dir / "model.joblib")
    (model_dir / "schema.json").write_text(
        json.dumps(make_schema(X, X_train, num_cols, cat_cols), indent=2, ensure_ascii=False),
        encoding="utf-8")
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    scored.to_csv(scored_path)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="écrit dans model/_check et data/processed/_check au lieu des fichiers officiels")
    args = ap.parse_args()
    if args.check:
        mdir, spath = ROOT / "model" / "_check", ROOT / "data" / "processed" / "_check" / "patients_scored.csv"
    else:
        mdir, spath = ROOT / "model", ROOT / "data" / "processed" / "patients_scored.csv"
    m = run(CLEAN_PATH, mdir, spath)
    print(json.dumps({k: m[k] for k in ["roc_auc_test", "pr_auc_test", "test_par_seuil", "niveaux_risque_test"]},
                     indent=2, ensure_ascii=False))
    print("Fichiers écrits dans :", mdir, "et", spath)