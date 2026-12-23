"""Explications SHAP pour CarePredict (logique reprise du notebook 03).

Usage :
    from src.explain import explain_patient, top_factors, global_importance_figure
    fig = explain_patient({"age": 75, "number_inpatient": 2})   # graphique cascade
    top_factors({"age": 75})                                     # tableau des facteurs

Les valeurs SHAP sont exprimées dans l'unité du modèle (pas en probabilités) :
positif = pousse le score vers « réadmis », négatif = le diminue.
"""
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from src.config import CLEAN_DATA_PATH  # noqa: E402
from src.predict import ROOT, _as_category, build_row, load_model, load_schema  # noqa: E402


def _clean_name(name):
    """'num__time_in_hospital' -> 'time_in_hospital'."""
    return name.split("__", 1)[-1]


@lru_cache(maxsize=1)
def _parts():
    """Charge une seule fois le préprocesseur, le classifieur et l'explainer."""
    model = load_model()
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    noms = [_clean_name(n) for n in prep.get_feature_names_out()]
    return prep, noms, shap.TreeExplainer(clf)


def _transform(X):
    prep, noms, _ = _parts()
    Xt = prep.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    return pd.DataFrame(Xt, columns=noms)


def _shap_values(Xt):
    explainer = _parts()[2]
    sv = explainer(Xt)
    if sv.values.ndim == 3:  # selon la version : on garde la classe « réadmis »
        sv = sv[:, :, 1]
    return sv


def explain_patient(patient: dict, max_display: int = 10):
    """Graphique cascade (waterfall) des facteurs d'un patient. Renvoie une figure matplotlib."""
    sv = _shap_values(_transform(build_row(patient)))
    plt.close("all")
    shap.plots.waterfall(sv[0], max_display=max_display, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def top_factors(patient: dict, n: int = 5) -> pd.DataFrame:
    """Les n facteurs qui influencent le plus le score de ce patient."""
    sv = _shap_values(_transform(build_row(patient)))
    df = pd.DataFrame({"facteur": sv.feature_names, "contribution": sv.values[0]})
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index)
    return df.head(n).reset_index(drop=True)


@lru_cache(maxsize=1)
def _global_sv(n):
    schema = load_schema()
    df = pd.read_csv(ROOT / CLEAN_DATA_PATH)
    X = df[schema["colonnes"]].sample(min(n, len(df)), random_state=42).copy()
    for c in schema["numeriques"]:
        X[c] = pd.to_numeric(X[c])
    for c in schema["categorielles"]:
        X[c] = X[c].map(_as_category)
    return _shap_values(_transform(X))


def global_importance_figure(n: int = 1000, max_display: int = 15):
    """Importance globale des variables (moyenne des |SHAP|) sur un échantillon de n patients."""
    sv = _global_sv(n)
    plt.close("all")
    shap.plots.bar(sv, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig

    