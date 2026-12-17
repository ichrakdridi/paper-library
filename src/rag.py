"""
Étape 3 — Le RAG : rechercher, répondre, résumer, comparer, en citant les passages sources.

Le principe est toujours le même :
  1. Récupération : Qdrant renvoie les passages les plus proches de la demande
     (filtrés si besoin par année, thème ou auteur).
  2. Génération : le LLM (Groq) répond UNIQUEMENT à partir de ces passages numérotés,
     et cite chaque passage utilisé avec son numéro : [1], [2]...

Ces fonctions sont utilisées par le serveur MCP, l'interface Streamlit et l'évaluation.
"""

import re

from src import config, index
from src.collecte import ajouter_a_la_bibliotheque, charger_articles, recuperer_article

PAS_DE_REPONSE = "Je ne trouve pas cette information dans la bibliothèque."

_llm = None
_juge = None


def configurer_llm(llm) -> None:
    """Permet aux tests d'utiliser un faux LLM (pour la génération ET pour le juge)."""
    global _llm, _juge
    _llm = _juge = llm


def llm():
    global _llm
    if _llm is None:
        from langchain_groq import ChatGroq
        _llm = ChatGroq(api_key=config.GROQ_API_KEY, model=config.LLM_MODEL, temperature=0, max_retries=6)
    return _llm


def llm_juge():
    """Le modèle qui NOTE les réponses pendant l'évaluation (différent de celui qui répond)."""
    global _juge
    if _juge is None:
        from langchain_groq import ChatGroq
        _juge = ChatGroq(api_key=config.GROQ_API_KEY, model=config.JUGE_MODEL, temperature=0, max_retries=6)
    return _juge


# Modèles de secours si le quota Groq est épuisé. L'évaluation le désactive : elle doit mesurer UN modèle précis.
SECOURS = True


def _quota_epuise(erreur: Exception) -> bool:
    return "429" in str(erreur) or "rate_limit" in str(erreur)


def _generer(prompt: str, juge: bool = False) -> str:
    global _juge, _llm
    if not juge:
        try:
            return llm().invoke(prompt).content.strip()
        except Exception as erreur:
            if not (SECOURS and _quota_epuise(erreur)):
                raise
            for modele in config.LLM_SECOURS:
                if modele == config.LLM_MODEL:
                    continue
                print(f"[LLM] quota de {config.LLM_MODEL} épuisé -> {modele}")
                config.LLM_MODEL, _llm = modele, None
                try:
                    return llm().invoke(prompt).content.strip()
                except Exception as erreur_secours:
                    if not _quota_epuise(erreur_secours):
                        raise
            raise
    try:
        return llm_juge().invoke(prompt).content.strip()
    except Exception as erreur:
        if "model_not_found" not in str(erreur):
            raise
        # le modèle juge n'existe pas (ou plus) chez Groq : on prend le modèle principal
        print(f"[juge] {config.JUGE_MODEL} indisponible chez Groq -> juge = {config.LLM_MODEL}")
        config.JUGE_MODEL = config.LLM_MODEL  # pour que le rapport indique le vrai juge
        _juge = llm()
        return _juge.invoke(prompt).content.strip()


# ----------------------------------------------------------------- récupération
def _filtre(annee_min=None, annee_max=None, theme=None, arxiv_id=None):
    from qdrant_client import models

    conditions = []
    if annee_min is not None or annee_max is not None:
        conditions.append(models.FieldCondition(key="metadata.annee", range=models.Range(gte=annee_min, lte=annee_max)))
    if theme:
        conditions.append(models.FieldCondition(key="metadata.theme", match=models.MatchValue(value=theme)))
    if arxiv_id:
        conditions.append(models.FieldCondition(key="metadata.arxiv_id", match=models.MatchValue(value=arxiv_id)))
    return models.Filter(must=conditions) if conditions else None


def rechercher(question: str, k: int = 5, annee_min: int | None = None, annee_max: int | None = None,
               theme: str | None = None, auteur: str | None = None, arxiv_id: str | None = None) -> list[dict]:
    """Les k passages les plus proches de la question, avec leur score et leurs métadonnées."""
    nb = k * 4 if auteur else k   # le filtre auteur se fait après la recherche : on en demande plus
    resultats = index.magasin().similarity_search_with_score(
        question, k=nb, filter=_filtre(annee_min, annee_max, theme, arxiv_id))
    passages = [{"score": round(float(score), 4), "texte": doc.page_content, **doc.metadata} for doc, score in resultats]
    if auteur:
        passages = [p for p in passages if auteur.lower() in " ".join(p["auteurs"]).lower()]
    return passages[:k]


def citation(passage: dict) -> str:
    """Référence lisible d'un passage : titre, année, identifiant arXiv, numéro du passage."""
    return f"{passage['titre']} ({passage['annee']}), arXiv:{passage['arxiv_id']}, passage {passage['passage']}"


def formater_sources(passages: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {citation(p)}\n« {p['texte']} »" for i, p in enumerate(passages, 1))


def numeros_cites(texte: str, nb_passages: int) -> list[int]:
    """Numéros de passages cités dans une réponse, ex. 'selon [2] et [1, 3]' -> [1, 2, 3]."""
    numeros = set()
    # formats acceptés : [2]  [1, 3]  [1][3]  [^2]  【2】  【2†L1-L5】  [Passage 2]
    for groupe in re.findall(r"[\[【]\s*(?:\^|passages?\s*)?(\d+(?:\s*[,;]\s*\d+)*)[^\]】]{0,20}[\]】]", texte, flags=re.I):
        numeros.update(int(n) for n in re.findall(r"\d+", groupe))
    return sorted(n for n in numeros if 1 <= n <= nb_passages)


CONSIGNES = (
    "Tu es un assistant de recherche scientifique. Réponds en français.\n"
    "Règles :\n"
    "- Utilise UNIQUEMENT les passages numérotés ci-dessous.\n"
    "- Après chaque information, cite le ou les passages utilisés avec leur numéro entre crochets, ex. [1] ou [2, 3].\n"
    f"- Si les passages ne permettent pas de répondre, réponds exactement : « {PAS_DE_REPONSE} »\n"
)


def _resultat(texte: str, passages: list[dict]) -> dict:
    cites = numeros_cites(texte, len(passages))
    return {"reponse": texte, "sources": passages, "sources_citees": [passages[n - 1] for n in cites]}


# ----------------------------------------------------------------- les fonctions de la bibliothèque
def repondre(question: str, k: int = 5, **filtres) -> dict:
    """RAG : répond à une question en citant les passages sources."""
    passages = rechercher(question, k=k, **filtres)
    if not passages:
        return {"reponse": PAS_DE_REPONSE, "sources": [], "sources_citees": []}
    prompt = f"{CONSIGNES}\nPassages :\n{formater_sources(passages)}\n\nQuestion : {question}\n\nRéponse :"
    return _resultat(_generer(prompt), passages)


def resumer_article(arxiv_id: str) -> dict:
    """Résumé d'un article, à partir de ses propres passages."""
    passages = rechercher("main contribution, method and results", k=10, arxiv_id=arxiv_id)
    if not passages:
        return {"reponse": f"L'article {arxiv_id} n'est pas dans la bibliothèque.", "sources": [], "sources_citees": []}
    passages.sort(key=lambda p: p["passage"])
    prompt = (f"{CONSIGNES}\nPassages :\n{formater_sources(passages)}\n\n"
              "Tâche : résume cet article en 4 points : problème, méthode, résultats, limites (si mentionnées).\n\nRésumé :")
    return _resultat(_generer(prompt), passages)


def resumer_collection(sujet: str | None = None, k: int = 12, **filtres) -> dict:
    """Résumé des grands thèmes de la collection, ou de ce qu'elle contient sur un sujet."""
    if sujet:
        passages = rechercher(sujet, k=k, **filtres)
        tache = f"Résume ce que la collection dit sur le sujet « {sujet} » : thèmes principaux, approches, tendances."
    else:
        # sans sujet : le premier passage (titre + début du résumé) des articles les plus récents
        articles = sorted(charger_articles(), key=lambda a: a["date_publication"], reverse=True)[:k]
        passages = []
        for a in articles:
            passages += rechercher(a["titre"], k=1, arxiv_id=a["arxiv_id"])
        tache = "Résume les grands thèmes de recherche présents dans cette collection d'articles."
    if not passages:
        return {"reponse": PAS_DE_REPONSE, "sources": [], "sources_citees": []}
    prompt = f"{CONSIGNES}\nPassages :\n{formater_sources(passages)}\n\nTâche : {tache}\n\nRésumé :"
    return _resultat(_generer(prompt), passages)


def comparer(sujet: str, arxiv_ids: list[str] | None = None, nb_articles: int = 4) -> dict:
    """Compare les résultats de plusieurs articles sur un même sujet, sous forme de tableau."""
    if arxiv_ids:
        passages = [p for a in arxiv_ids for p in rechercher(sujet, k=2, arxiv_id=a)]
    else:
        passages, vus = [], set()
        for p in rechercher(sujet, k=nb_articles * 4):
            if p["arxiv_id"] not in vus and len(vus) < nb_articles:
                vus.add(p["arxiv_id"])
            if p["arxiv_id"] in vus:
                passages.append(p)
    if not passages:
        return {"reponse": PAS_DE_REPONSE, "sources": [], "sources_citees": []}
    prompt = (f"{CONSIGNES}\nPassages :\n{formater_sources(passages)}\n\n"
              f"Tâche : compare les articles sur le sujet « {sujet} ». Fais un tableau Markdown avec les colonnes "
              "Article | Méthode | Résultat principal | Limite, avec une citation dans chaque ligne, "
              "puis 2 phrases sur leurs points communs et leurs différences.\n\nComparaison :")
    return _resultat(_generer(prompt), passages)


def ajouter_article(arxiv_id: str) -> str:
    """Ajoute un article arXiv à la bibliothèque et l'indexe."""
    article = recuperer_article(arxiv_id)
    if article is None:
        return f"Aucun article arXiv trouvé pour l'identifiant {arxiv_id}."
    if not ajouter_a_la_bibliotheque(article):
        return f"L'article « {article['titre']} » est déjà dans la bibliothèque."
    nb = index.indexer([article])
    return f"Article ajouté : « {article['titre']} » ({article['annee']}), {nb} passage(s) indexé(s)."
