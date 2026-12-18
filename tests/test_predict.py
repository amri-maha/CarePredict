from src.predict import predict_risk


def test_sortie_valide():
    r = predict_risk({})
    assert 0 <= r["score"] <= 1
    assert r["level"] in ("faible", "moyen", "eleve")


def test_antecedents_augmentent_le_risque():
    bas = predict_risk({"number_inpatient": 0, "number_emergency": 0})
    haut = predict_risk({"number_inpatient": 5, "number_emergency": 4})
    assert haut["score"] > bas["score"]