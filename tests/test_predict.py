import json

import pytest

from src.predict import (LEVELS, METRICS_PATH, SCHEMA_PATH, build_row, load_model,
                         load_schema, predict_risk, risk_level)


def test_modele_charge():
    model = load_model()
    assert list(model.named_steps) == ["prep", "clf"]


def test_sortie_valide():
    r = predict_risk({})
    assert set(r) == {"score", "level"}
    assert 0 <= r["score"] <= 1
    assert r["level"] in LEVELS


def test_colonnes_coherentes_avec_le_schema():
    s = load_schema()
    assert len(s["colonnes"]) == 43
    assert len(s["numeriques"]) == 9 and len(s["categorielles"]) == 34
    assert set(s["numeriques"]) | set(s["categorielles"]) == set(s["colonnes"])
    assert set(s["defauts"]) == set(s["colonnes"])
    prep = load_model().named_steps["prep"]
    assert list(prep.transformers_[0][2]) == s["numeriques"]
    assert list(prep.transformers_[1][2]) == s["categorielles"]
    assert list(build_row({}).columns) == s["colonnes"]


def test_patient_incomplet_equivaut_aux_defauts():
    s = load_schema()
    assert predict_risk({"age": 80}) == predict_risk({**s["defauts"], "age": 80})
    assert predict_risk({}) == predict_risk(s["defauts"])


def test_valeur_none_prend_le_defaut():
    assert predict_risk({"age": None}) == predict_risk({})


def test_categorie_inconnue_ne_plante_pas():
    r = predict_risk({"race": "CategorieInventee", "diag_1": "XYZ"})
    assert 0 <= r["score"] <= 1 and r["level"] in LEVELS


def test_champ_inconnu_ignore():
    assert predict_risk({"champ_inexistant": 1}) == predict_risk({})


def test_codes_numeriques_normalises():
    assert predict_risk({"admission_type_id": 2}) == predict_risk({"admission_type_id": "2"})
    assert predict_risk({"admission_type_id": 2.0}) == predict_risk({"admission_type_id": "2"})


def test_nombre_invalide_leve_une_erreur_claire():
    with pytest.raises(ValueError, match="age"):
        predict_risk({"age": "abc"})


def test_prediction_deterministe():
    p = {"age": 70, "number_inpatient": 2}
    assert predict_risk(p) == predict_risk(p)


def test_niveaux_alignes_sur_les_seuils():
    seuils = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["seuils"]
    assert risk_level(seuils["moyen"] - 1e-6) == "faible"
    assert risk_level(seuils["moyen"]) == "moyen"
    assert risk_level(seuils["eleve"] - 1e-6) == "moyen"
    assert risk_level(seuils["eleve"]) == "eleve"
    assert risk_level(1.0) == "eleve" and risk_level(0.0) == "faible"