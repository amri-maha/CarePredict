"""CarePredict : page d'accueil et tableau de bord des données.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CLEAN_DATA_PATH, TARGET  # noqa: E402

st.set_page_config(page_title="CarePredict", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / CLEAN_DATA_PATH)


st.title("CarePredict")
st.markdown(
    "Aide à la décision pour réduire les **réadmissions hospitalières à 30 jours** "
    "(patients diabétiques, données *Diabetes 130-US Hospitals*, 1999-2008)."
)
st.info(
    "Pages disponibles dans le menu de gauche : **Prédiction** (score d'un patient et "
    "facteurs influents) et **Patients prioritaires** (liste triée, filtres, export CSV)."
)

try:
    df = load_data()
except FileNotFoundError:
    st.error(f"Fichier introuvable : {CLEAN_DATA_PATH}. Lance d'abord le prétraitement.")
    st.stop()

# --- Indicateurs clés ---
taux = df[TARGET].mean() * 100
c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients", f"{len(df):,}".replace(",", " "))
c2.metric("Réadmis à moins de 30 jours", f"{taux:.1f} %")
c3.metric("Âge moyen", f"{df['age'].mean():.0f} ans")
c4.metric("Durée moyenne de séjour", f"{df['time_in_hospital'].mean():.1f} jours")
st.caption(
    f"Classes déséquilibrées : environ 1 patient sur {round(100 / taux)} est réadmis. "
    "C'est pourquoi on évalue le modèle avec l'AUC-PR et le Recall, pas avec l'accuracy."
)

st.divider()

# --- Graphiques ---
g1, g2 = st.columns(2)

with g1:
    st.subheader("Taux de réadmission par tranche d'âge")
    par_age = df.groupby("age")[TARGET].mean().mul(100).round(2)
    par_age.index = [f"{int(a) - 5}-{int(a) + 5}" for a in par_age.index]
    st.bar_chart(par_age, y_label="Réadmis (%)", x_label="Âge")

with g2:
    st.subheader("Taux de réadmission selon les hospitalisations antérieures")
    hosp = df["number_inpatient"].clip(upper=5)
    par_hosp = df.groupby(hosp)[TARGET].mean().mul(100).round(2)
    par_hosp.index = [str(i) if i < 5 else "5+" for i in par_hosp.index]
    st.bar_chart(par_hosp, y_label="Réadmis (%)", x_label="Hospitalisations l'année précédente")

g3, g4 = st.columns(2)

with g3:
    st.subheader("Répartition des durées de séjour")
    st.bar_chart(
        df["time_in_hospital"].value_counts().sort_index(),
        y_label="Patients",
        x_label="Durée du séjour (jours)",
    )

with g4:
    st.subheader("Taux de réadmission selon le traitement à l'insuline")
    par_insuline = df.groupby("insulin")[TARGET].mean().mul(100).round(2)
    st.bar_chart(par_insuline, y_label="Réadmis (%)", x_label="Insuline")

st.divider()

# --- Exploration libre ---
st.subheader("Explorer une variable")
variables = [c for c in df.columns if c != TARGET]
col = st.selectbox("Variable", variables, index=variables.index("gender") if "gender" in variables else 0)
if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 15:
    st.bar_chart(df[col].value_counts(bins=15).sort_index().rename(index=str), y_label="Patients")
else:
    st.bar_chart(df[col].value_counts().head(15), y_label="Patients")

with st.expander("Aperçu des données"):
    st.dataframe(df.head(100))

st.caption("Profils de patients (clustering) : à venir, issus du notebook de profils.")