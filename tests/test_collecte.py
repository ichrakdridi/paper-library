"""Tests de l'étape 1, sans internet."""

from src.collecte import dedoublonner, id_sans_version, repartir, requete_arxiv, titre_normalise


def test_id_sans_version():
    assert id_sans_version("http://arxiv.org/abs/2401.01234v2") == "2401.01234"
    assert id_sans_version("http://arxiv.org/abs/2401.01234v1") == "2401.01234"


def test_titre_normalise():
    assert titre_normalise("  BERT:  Pre-training of Deep... ") == "bert pre training of deep"


def test_dedoublonner_par_id_et_par_titre():
    articles = [
        {"arxiv_id": "1", "titre": "A Study of NLP"},
        {"arxiv_id": "1", "titre": "A Study of NLP"},     # même identifiant
        {"arxiv_id": "2", "titre": "a study of NLP!"},    # même titre, autre identifiant
        {"arxiv_id": "3", "titre": "Another paper"},
    ]
    uniques, doublons = dedoublonner(articles)
    assert [a["arxiv_id"] for a in uniques] == ["1", "3"]
    assert doublons == 2


def test_repartition_par_annee():
    assert repartir(240, [2021, 2022, 2023, 2024, 2025, 2026]) == {a: 40 for a in range(2021, 2027)}
    assert sum(repartir(200, [2021, 2022, 2023]).values()) == 200


def test_requete_avec_annee():
    assert requete_arxiv("cs.CL", 2023) == "cat:cs.CL AND submittedDate:[202301010000 TO 202312312359]"
