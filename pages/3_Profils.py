"""Page Profils de patients : résultats du clustering (PCA + K-Means + UMAP).

Lit les fichiers produits par le notebook 01b :
data/processed/profils_clusters.csv et reports/figures/umap_clusters.png
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PROFILS_PATH = ROOT / "data" / "processed" / "profils_clusters.csv"
UMAP_PATH = ROOT / "reports" / "figures" / "umap_clusters.png"

st.set_page_config(page_title="Profils de patients", layout="wide")

# Noms et descriptions issus de l'interprétation du notebook (K = 4).
# À mettre à jour si le clustering est relancé avec d'autres paramètres.
NOMS = {
    0: "Séjours courts, peu d'antécédents",
    1: "Séjours longs, polymédication",
    2: "Forte utilisation des urgences",
    3: "Patients âgés, séjours moyens",
}
DESCRIPTIONS = {
    0: "Patients plus jeunes, séjour court, peu de médicaments et quasiment aucun antécédent "
       "d'urgence ou d'hospitalisation. C'est le profil au risque le plus faible.",
    1: "Séjour long, nombreuses analyses et procédures, beaucoup de médicaments et de diagnostics, "
       "traitement à l'insuline avec changement de traitement. Patients à la prise en charge lourde.",
    2: "Séjour de durée moyenne mais nombreux passages aux urgences et hospitalisations l'année "
       "précédente. C'est le plus petit groupe, le plus distinct sur la projection UMAP "
       "et celui dont le taux de réadmission est le plus élevé.",
    3: "Patients les plus âgés, séjour moyen, peu de procédures, sans insuline ni changement de "
       "traitement. C'est le groupe le plus nombreux, au taux proche de la moyenne.",
}
LABELS = {
    "patients": "Patients",
    "part_%": "Part (%)",
    "readmis_30j_%": "Réadmis à 30 jours (%)",
    "age": "Âge moyen",
    "time_in_hospital": "Durée de séjour (j)",
    "num_lab_procedures": "Analyses de labo",
    "num_procedures": "Procédures",
    "num_medications": "Médicaments",
    "number_outpatient": "Visites ambulatoires",
    "number_emergency": "Urgences",
    "number_inpatient": "Hospitalisations",
    "number_diagnoses": "Diagnostics",
}


@st.cache_data
def load_profils():
    return pd.read_csv(PROFILS_PATH, index_col="cluster")


st.title("Profils de patients")
st.markdown(
    "Le clustering (PCA puis K-Means) regroupe les patients selon leurs caractéristiques "
    "médicales et leur historique de soins, **sans utiliser** la variable de réadmission. "
    "On regarde ensuite si le taux de réadmission diffère d'un profil à l'autre."
)

try:
    profil = load_profils()
except FileNotFoundError:
    st.error(
        "Fichier introuvable : data/processed/profils_clusters.csv. "
        "Exécute le notebook 01b_profils_clustering.ipynb (section 9)."
    )
    st.stop()

taux_global = (profil["patients"] * profil["readmis_30j_%"]).sum() / profil["patients"].sum()

# --- Indicateurs par cluster ---
cols = st.columns(len(profil))
for col, (c, row) in zip(cols, profil.iterrows()):
    col.metric(
        f"Cluster {c} : {NOMS.get(c, '')}",
        f"{row['readmis_30j_%']:.1f} %",
        delta=f"{row['readmis_30j_%'] - taux_global:+.1f} pt vs moyenne",
        delta_color="inverse",
        help=f"{int(row['patients']):,} patients ({row['part_%']:.1f} %)".replace(",", " "),
    )
st.caption(
    f"Taux de réadmission à 30 jours (moyenne globale : {taux_global:.1f} %). "
    "L'écart entre profils est réel mais l'effet est faible (V de Cramér = 0,069) : "
    "le profil ne suffit pas à prédire la réadmission d'un patient."
)

st.divider()

# --- UMAP et taux par cluster ---
g1, g2 = st.columns(2)
with g1:
    st.subheader("Projection UMAP")
    if UMAP_PATH.exists():
        st.image(str(UMAP_PATH))
        st.caption(
            "Le cluster 2 forme un groupe isolé ; les clusters 0, 1 et 3 se chevauchent : "
            "les profils sont des zones d'un continuum de patients."
        )
    else:
        st.info("Image introuvable : reports/figures/umap_clusters.png (notebook 01b, section 6).")
with g2:
    st.subheader("Taux de réadmission par profil")
    taux = profil["readmis_30j_%"].copy()
    taux.index = [f"Cluster {c}" for c in taux.index]
    st.bar_chart(taux, y_label="Réadmis (%)")

st.divider()

# --- Description détaillée ---
st.subheader("Détail de chaque profil")
onglets = st.tabs([f"Cluster {c}" for c in profil.index])
for onglet, (c, row) in zip(onglets, profil.iterrows()):
    with onglet:
        st.markdown(f"**{NOMS.get(c, 'Profil ' + str(c))}**")
        st.write(DESCRIPTIONS.get(c, ""))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Patients", f"{int(row['patients']):,}".replace(",", " "))
        m2.metric("Âge moyen", f"{row['age']:.0f} ans")
        m3.metric("Durée de séjour", f"{row['time_in_hospital']:.1f} j")
        m4.metric("Médicaments", f"{row['num_medications']:.0f}")

with st.expander("Tableau comparatif des profils"):
    st.dataframe(profil.rename(columns=LABELS))