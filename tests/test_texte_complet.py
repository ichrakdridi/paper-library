"""Tests de l'expérience « texte complet » (sans internet : aucun PDF téléchargé)."""

from src import config, index
from src.texte_complet import fichier_texte, nettoyer

ARTICLE = {"arxiv_id": "2401.00001", "titre": "Un titre", "resume": "Un résumé court.", "auteurs": ["A. B"],
           "annee": 2024, "theme": "cs.CL", "url": "http://arxiv.org/abs/2401.00001v1"}


def test_nettoyer_recolle_les_mots_et_retire_les_references():
    brut = "Intro de la repre-\nsentation des textes.\n" + "Corps de l'article. " * 50 + "\nReferences\n[1] Un autre article."
    propre = nettoyer(brut)
    assert "representation" in propre
    assert "[1] Un autre article" not in propre


def test_mode_resume_par_defaut(monkeypatch):
    monkeypatch.setattr(config, "TEXTE_COMPLET", False)
    documents, _ = index.decouper([ARTICLE])
    assert all(d.metadata["source"] == "résumé" for d in documents)


def test_mode_texte_complet_utilise_le_texte_extrait(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TEXTE_COMPLET", True)
    monkeypatch.setattr(config, "TEXTES_DIR", tmp_path)
    fichier_texte(ARTICLE["arxiv_id"]).write_text("Section 4. We use the SQuAD dataset. " * 40, encoding="utf-8")
    documents, _ = index.decouper([ARTICLE])
    assert documents[0].metadata["source"] == "texte complet"
    assert len(documents) > 1
    assert any("SQuAD" in d.page_content for d in documents)
