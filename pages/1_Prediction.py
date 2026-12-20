"""Page Prédiction : formulaire patient -> score de risque (CarePredict).

Lancer depuis la racine : streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import INPUT_COLUMNS  # noqa: E402
from src.predict import load_schema, load_thresholds, predict_risk  # noqa: E402

st.set_page_config(page_title="Prédiction du risque", layout="wide")

# --- Libellés et choix du formulaire (valeurs du dataset UCI) ---
LABELS = {
    "age": "Tranche d'âge",
    "gender": "Sexe",
    "time_in_hospital": "Durée du séjour (jours)",
    "num_lab_procedures": "Nombre d'analyses de laboratoire",
    "num_procedures": "Nombre de procédures",
    "num_medications": "Nombre de médicaments",
    "number_outpatient": "Visites ambulatoires (année précédente)",
    "number_emergency": "Urgences (année précédente)",
    "number_inpatient": "Hospitalisations (année précédente)",
    "number_diagnoses": "Nombre de diagnostics",
    "diag_1": "Diagnostic principal (code CIM-9)",
    "A1Cresult": "Résultat HbA1c",
    "insulin": "Insuline",
    "change": "Changement de traitement",
    "diabetesMed": "Médicament antidiabétique prescrit",
}
CHOICES = {
    "age": [f"[{a}-{a + 10})" for a in range(0, 100, 10)],
    "gender": ["Female", "Male"],
    "A1Cresult": ["None", "Norm", ">7", ">8"],
    "insulin": ["No", "Steady", "Up", "Down"],
    "change": ["No", "Ch"],
    "diabetesMed": ["Yes", "No"],
}
NUMBERS = {  # (min, max)
    "time_in_hospital": (1, 14),
    "num_lab_procedures": (0, 150),
    "num_procedures": (0, 6),
    "num_medications": (0, 90),
    "number_outpatient": (0, 50),
    "number_emergency": (0, 80),
    "number_inpatient": (0, 25),
    "number_diagnoses": (1, 16),
}
LEVELS_UI = {"faible": "Faible", "moyen": "Moyen", "eleve": "Élevé"}

def age_to_number(tranche):
    """'[70-80)' -> 75 (milieu de la tranche, comme dans preprocessing.py)."""
    return int(str(tranche).strip("[)").split("-")[0]) + 5


defauts = load_schema().get("defauts", {})


def field(col, container):
    """Crée le widget adapté à la colonne et renvoie sa valeur."""
    label = LABELS.get(col, col)
    default = defauts.get(col)
    if col in CHOICES:
        opts = CHOICES[col]
        idx = opts.index(str(default)) if str(default) in opts else 0
        return container.selectbox(label, opts, index=idx, key=col)
    if col in NUMBERS:
        lo, hi = NUMBERS[col]
        try:
            val = min(max(int(float(default)), lo), hi)
        except (TypeError, ValueError):
            val = lo
        return container.number_input(label, min_value=lo, max_value=hi, value=val, step=1, key=col)
    return container.text_input(label, value="" if default is None else str(default), key=col)


st.title("Prédiction du risque de réadmission à 30 jours")
st.warning(
    "Le score est un **indice de priorité** issu du modèle (classement des patients), "
    "pas une probabilité calibrée de réadmission. Il aide à prioriser le suivi, "
    "il ne remplace pas un avis médical."
)

with st.form("patient_form"):
    st.subheader("Profil du patient")
    cols = st.columns(3)
    patient = {c: field(c, cols[i % 3]) for i, c in enumerate(INPUT_COLUMNS)}
    submitted = st.form_submit_button("Prédire le risque", type="primary")

if submitted:
    patient = {k: (v if v != "" else None) for k, v in patient.items()}
    patient["age"] = age_to_number(patient["age"])
    try:
        result = predict_risk(patient)
    except Exception as e:  # modèle absent, valeur invalide, etc.
        st.error(f"Impossible de calculer la prédiction : {e}")
        st.stop()

    score, level = result["score"], result["level"]
    seuils = load_thresholds()

    st.subheader("Résultat")
    c1, c2 = st.columns([1, 2])
    c1.metric("Score de risque", f"{score:.2f}")
    message = f"Niveau de risque : **{LEVELS_UI[level]}**"
    {"faible": c2.success, "moyen": c2.warning, "eleve": c2.error}[level](message)
    st.progress(min(max(score, 0.0), 1.0))
    st.caption(
        f"Seuils : moyen à partir de {seuils['moyen']:.2f}, "
        f"élevé à partir de {seuils['eleve']:.2f}."
    )

    st.subheader("Facteurs influents")
    try:
        from src.explain import explain_patient
    except ImportError:
        st.info("Explication SHAP : à brancher avec src/explain.py.")
    else:
        fig = explain_patient(patient)  # TODO : adapter à la fonction réelle
        st.pyplot(fig)
    with st.expander("Importance globale des variables"):
        from src.explain import global_importance_figure
        st.pyplot(global_importance_figure())