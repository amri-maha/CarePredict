"""Préparation des données CarePredict.

Reprend à l'identique les traitements validés dans notebooks/02_preprocessing.ipynb.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "diabetic_data.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "clean_data.csv"

TARGET = "readmitted_30d"

COLONNES_SUPPRIMEES = ["weight", "payer_code", "examide", "citoglipton"]
# Sortie : décès (11, 19, 20, 21) et hospice (13, 14) : pas de réadmission possible
SORTIES_EXCLUES = [11, 13, 14, 19, 20, 21]

INCONNUS_ADMISSION_TYPE = [5, 6, 8]
INCONNUS_ADMISSION_SOURCE = [9, 15, 17, 20, 21]
INCONNUS_DISCHARGE = [18, 25, 26]
SEUIL_CODES_RARES = 100
NB_SPECIALITES_CONSERVEES = 10


def load_raw(path=RAW_PATH):
    """Charge les données brutes ('?' = valeur manquante)."""
    return pd.read_csv(path, na_values="?", low_memory=False)


def add_target(df):
    """Cible : 1 si réadmission à moins de 30 jours, 0 sinon."""
    df = df.copy()
    df[TARGET] = (df["readmitted"] == "<30").astype(int)
    return df


def drop_unusable(df):
    """Retire colonnes inutilisables, genre invalide, décès/hospice."""
    df = df.drop(columns=COLONNES_SUPPRIMEES)
    df = df[df["gender"] != "Unknown/Invalid"]
    df = df[~df["discharge_disposition_id"].isin(SORTIES_EXCLUES)]
    return df


def keep_first_stay(df):
    """Un seul séjour par patient : le premier (ordre de encounter_id)."""
    df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")
    return df.drop(columns=["encounter_id", "patient_nbr", "readmitted"])


def _regrouper(df, col, inconnus, seuil=SEUIL_CODES_RARES):
    s = df[col].astype(str)
    s = s.where(~df[col].isin(inconnus), "Inconnu")
    freq = s.value_counts()
    rares = freq[(freq < seuil) & (freq.index != "Inconnu")].index
    return s.where(~s.isin(rares), "Autre")


def group_id_columns(df):
    """Colonnes de codes -> catégories (texte), codes inconnus et rares regroupés."""
    df = df.copy()
    df["admission_type_id"] = _regrouper(df, "admission_type_id", INCONNUS_ADMISSION_TYPE)
    df["admission_source_id"] = _regrouper(df, "admission_source_id", INCONNUS_ADMISSION_SOURCE)
    df["discharge_disposition_id"] = _regrouper(df, "discharge_disposition_id", INCONNUS_DISCHARGE)
    return df


def diag_group(code):
    """Regroupe un code CIM-9 en grande famille de maladies."""
    if pd.isna(code):
        return "Inconnu"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Autre"
    val = float(code)
    if 250 <= val < 251:
        return "Diabete"
    if 390 <= val <= 459 or val == 785:
        return "Circulatoire"
    if 460 <= val <= 519 or val == 786:
        return "Respiratoire"
    if 520 <= val <= 579 or val == 787:
        return "Digestif"
    if 580 <= val <= 629 or val == 788:
        return "Genito-urinaire"
    if 710 <= val <= 739:
        return "Musculo-squelettique"
    if 800 <= val <= 999:
        return "Traumatisme"
    if 140 <= val <= 239:
        return "Tumeurs"
    return "Autre"


def group_diagnoses(df):
    df = df.copy()
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].apply(diag_group)
    return df


def handle_missing(df):
    """Valeurs manquantes, spécialité médicale (top 10) et âge (milieu de tranche)."""
    df = df.copy()
    for col in ["max_glu_serum", "A1Cresult"]:
        df[col] = df[col].fillna("Non_realise")
    df["race"] = df["race"].fillna("Inconnu")

    df["medical_specialty"] = df["medical_specialty"].fillna("Inconnu")
    top = df["medical_specialty"].value_counts().head(NB_SPECIALITES_CONSERVEES).index
    df["medical_specialty"] = df["medical_specialty"].where(
        df["medical_specialty"].isin(top), "Autre"
    )

    df["age"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5
    return df


def clean(df_raw):
    """Pipeline complet de nettoyage, dans l'ordre du notebook 02."""
    df = add_target(df_raw)
    df = drop_unusable(df)
    df = keep_first_stay(df)
    df = group_id_columns(df)
    df = group_diagnoses(df)
    df = handle_missing(df)
    return df


def save_clean(df, path=CLEAN_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run(raw_path=RAW_PATH, out_path=CLEAN_PATH):
    df = clean(load_raw(raw_path))
    save_clean(df, out_path)
    return df


if __name__ == "__main__":
    out = run()
    print(f"Lignes : {len(out)} | Colonnes : {out.shape[1]}")
    print("Taux de réadmission <30 j :", round(out[TARGET].mean(), 4))
    print("Manquants restants :", int(out.isna().sum().sum()))