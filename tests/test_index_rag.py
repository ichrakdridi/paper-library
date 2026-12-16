"""Tests des étapes 2 et 3 : index Qdrant et RAG avec citations."""

from src import index, rag
from tests.conftest import ARTICLES


def test_decoupage_garde_les_metadonnees():
    documents, ids = index.decouper(ARTICLES)
    assert len(documents) == len(ids) >= 2
    assert documents[0].metadata["auteurs"] == ["Amina Ben Ali", "John Smith"]
    assert documents[0].metadata["annee"] == 2024


def test_reindexer_ne_cree_pas_de_doublons(bibliotheque):
    avant = index.client().count(index.config.COLLECTION).count
    index.indexer(ARTICLES)
    assert index.client().count(index.config.COLLECTION).count == avant
    assert index.articles_indexes() == {"2401.00001", "2501.00002"}


def test_filtre_par_annee_et_par_auteur(bibliotheque):
    assert {p["annee"] for p in rag.rechercher("translation", k=5, annee_min=2025)} == {2025}
    assert {p["arxiv_id"] for p in rag.rechercher("translation", k=5, auteur="curie")} == {"2501.00002"}


def test_numeros_cites():
    assert rag.numeros_cites("Selon [2] et [1, 3]. Faux : [9]", 3) == [1, 2, 3]


def test_repondre_renvoie_les_sources_citees(bibliotheque, faux_llm):
    faux_llm(["La rétro-traduction améliore le BLEU de 3 points [1]."])
    resultat = rag.repondre("How to improve low-resource translation?", k=2)
    assert len(resultat["sources"]) == 2
    assert resultat["sources_citees"] == [resultat["sources"][0]]


def test_resumer_un_article_inconnu(bibliotheque):
    assert "pas dans la bibliothèque" in rag.resumer_article("9999.99999")["reponse"]


def test_comparer_utilise_plusieurs_articles(bibliotheque, faux_llm):
    faux_llm(["| Article | Méthode | Résultat | Limite |"])
    resultat = rag.comparer("generation", nb_articles=2)
    assert len({p["arxiv_id"] for p in resultat["sources"]}) == 2


def test_formats_de_citation():
    from src.rag import numeros_cites
    assert numeros_cites("selon [2] et [1, 3]", 5) == [1, 2, 3]
    assert numeros_cites("voir 【2】 et 【4†L1-L5】", 5) == [2, 4]
    assert numeros_cites("en [2021] et [12]", 5) == []
