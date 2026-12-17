"""Tests des métriques de l'étape 6."""

from src.evaluation import fuite, mots_rares, mrr, rang_article, recall_at_k


def test_rang_compte_chaque_article_une_seule_fois():
    passages = [{"arxiv_id": "A"}, {"arxiv_id": "A"}, {"arxiv_id": "B"}]
    assert rang_article(passages, "B") == 2
    assert rang_article(passages, "C") is None


def test_recall_et_mrr():
    rangs = [1, 2, None, 4]
    assert recall_at_k(rangs, 1) == 0.25
    assert recall_at_k(rangs, 3) == 0.5
    assert round(mrr(rangs), 4) == round((1 + 0.5 + 0 + 0.25) / 4, 4)


def test_mots_rares_et_fuite():
    assert "titans" in mots_rares("Titans: Learning to Memorize at Test Time")
    assert {"ernie-vilg", "vilg"} <= mots_rares("ERNIE-ViLG 2.0: Improving Text-to-Image Diffusion")
    assert fuite("What does the Titans architecture achieve?", "Titans: Learning to Memorize at Test Time")
    assert not fuite("How can a model memorize long contexts at test time?", "Titans: Learning to Memorize at Test Time")
