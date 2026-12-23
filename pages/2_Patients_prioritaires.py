"""Page Patients prioritaires : liste triée par risque, filtres, export CSV (CarePredict).
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SCORED_PATH  # noqa: E402

st.set_page_config(page_title="Patients prioritaires", layout="wide")

LEVELS_UI = {"eleve": "Élevé", "moyen": "Moyen", "faible": "Faible"}
COLS = [
    "id_patient", "score_risque", "niveau_risque", "age", "gender",
    "time_in_hospital", "number_inpatient", "number_emergency",
    "num_medications", "number_diagnoses", "diag_1", "insulin", "readmitted_30d",
]


@st.cache_data
def load_scored():
    return pd.read_csv(ROOT / SCORED_PATH)


st.title("Patients prioritaires pour le suivi")
st.warning(
    "Le score est un **indice de priorité** (classement), pas une probabilité calibrée "
    "de réadmission. Il aide à choisir qui suivre en premier."
)

try:
    df = load_scored()
except FileNotFoundError:
    st.error(f"Fichier introuvable : {SCORED_PATH}. Lance d'abord l'entraînement du modèle.")
    st.stop()

# --- Filtres ---
st.sidebar.header("Filtres")
niveaux = st.sidebar.multiselect(
    "Niveau de risque", list(LEVELS_UI), default=["eleve", "moyen"], format_func=LEVELS_UI.get
)
score_min = st.sidebar.slider("Score minimum", 0.0, 1.0, 0.0, 0.01)
sexes_possibles = sorted(df["gender"].dropna().unique())
sexes = st.sidebar.multiselect("Sexe", sexes_possibles, default=sexes_possibles)

mask = df["niveau_risque"].isin(niveaux) & (df["score_risque"] >= score_min) & df["gender"].isin(sexes)

if pd.api.types.is_numeric_dtype(df["age"]):
    a_min, a_max = int(df["age"].min()), int(df["age"].max())
    age_range = st.sidebar.slider("Âge", a_min, a_max, (a_min, a_max))
    mask &= df["age"].between(*age_range)

top_n = st.sidebar.number_input("Nombre de patients affichés", 10, 5000, 100, step=10)

filtre = df[mask]

# --- Indicateurs ---
c1, c2, c3 = st.columns(3)
c1.metric("Patients correspondants", f"{len(filtre):,}".replace(",", " "))
c2.metric("Score moyen", f"{filtre['score_risque'].mean():.2f}" if len(filtre) else "–")
c3.metric(
    "Réadmis dans les 30 jours (historique)",
    f"{filtre['readmitted_30d'].mean() * 100:.1f} %" if len(filtre) else "–",
)

# --- Tableau trié ---
vue = (
    filtre.sort_values("score_risque", ascending=False)
    .head(int(top_n))[[c for c in COLS if c in filtre.columns]]
    .copy()
)
vue["niveau_risque"] = vue["niveau_risque"].map(LEVELS_UI)

st.subheader(f"Top {len(vue)} patients par score de risque")
st.dataframe(
    vue,
    hide_index=True,
    column_config={
        "id_patient": "Patient",
        "score_risque": st.column_config.ProgressColumn(
            "Score de risque", min_value=0.0, max_value=1.0, format="%.2f"
        ),
        "niveau_risque": "Niveau",
        "age": "Âge",
        "gender": "Sexe",
        "time_in_hospital": "Durée séjour (j)",
        "number_inpatient": "Hospitalisations",
        "number_emergency": "Urgences",
        "num_medications": "Médicaments",
        "number_diagnoses": "Diagnostics",
        "diag_1": "Diagnostic principal",
        "insulin": "Insuline",
        "readmitted_30d": "Réadmis réellement (historique)",
    },
)

st.download_button(
    "Exporter en CSV",
    data=vue.to_csv(index=False).encode("utf-8-sig"),
    file_name="patients_prioritaires.csv",
    mime="text/csv",
)

# --- Cohérence du score avec la réalité ---
with st.expander("Le score est-il cohérent avec la réalité ?"):
    resume = (
        df.groupby("niveau_risque")["readmitted_30d"]
        .agg(patients="count", taux_readmission="mean")
        .reindex(["eleve", "moyen", "faible"])
    )
    resume.index = [LEVELS_UI[i] for i in resume.index]
    resume["taux_readmission"] = (resume["taux_readmission"] * 100).round(1).astype(str) + " %"
    resume = resume.rename(columns={"patients": "Patients", "taux_readmission": "Réadmis réellement"})
    st.dataframe(resume)
    st.caption("Un bon classement donne un taux de réadmission plus élevé pour les niveaux élevés.")