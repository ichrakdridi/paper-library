"""
Étape 5 — Benchmark : évaluer la récupération ET la génération.

Deux jeux de questions :
  - standard  (data/eval/questions.json)           : le LLM peut citer le nom de la méthode -> recherche facile
  - difficile (data/eval/questions_difficiles.json) : formulées sans nom propre, comme un vrai chercheur
       python -m src.evaluation questions --difficile --n 60
       python -m src.evaluation evaluer --difficile --generation 54

1) Questions (au moins 50). Pour chaque article tiré au hasard, le LLM écrit UNE question précise
   dont la réponse se trouve dans cet article. On connaît donc le bon article pour chaque question.
       python -m src.evaluation questions --n 60
   -> data/eval/questions.json   (à relire : supprimer les questions trop vagues)

2) Évaluation
       python -m src.evaluation evaluer --generation 20
   Récupération (toutes les questions) :
     - Recall@k : le bon article est-il dans les k premiers articles retrouvés ?
     - MRR      : moyenne de 1/rang du bon article (1 si premier, 1/2 si deuxième...).
   Génération (sur un sous-ensemble, pour limiter les appels à Groq) :
     - citation correcte : la réponse cite-t-elle un passage du bon article ?
     - fidélité : un LLM juge note de 1 à 5 si la réponse est appuyée par les passages ;
     - abstention : la réponse dit-elle « je ne trouve pas » ?
   -> data/eval/resultats.json et data/eval/resultats.md
"""

import argparse
import json
import random
import re
import statistics
from datetime import datetime

from src import config, rag
from src.collecte import charger_articles

rag.SECOURS = False   # une évaluation mesure UN modèle : pas de bascule silencieuse vers un autre

FICHIER_QUESTIONS = config.EVAL_DIR / "questions.json"
# Questions « difficiles » : formulées sans le nom de la méthode, comme un vrai chercheur
FICHIER_DIFFICILES = config.EVAL_DIR / "questions_difficiles.json"
# Questions SANS réponse dans la bibliothèque : le système doit répondre « je ne trouve pas »
FICHIER_HORS_SUJET = config.EVAL_DIR / "questions_hors_sujet.json"
VALEURS_K = (1, 3, 5, 10)


# ----------------------------------------------------------------- métriques (fonctions pures, testées)
def rang_article(passages: list[dict], arxiv_id_attendu: str) -> int | None:
    """Rang (1, 2, 3...) du bon article parmi les ARTICLES retrouvés (un article compte une seule fois)."""
    articles_vus = []
    for p in passages:
        if p["arxiv_id"] not in articles_vus:
            articles_vus.append(p["arxiv_id"])
    return articles_vus.index(arxiv_id_attendu) + 1 if arxiv_id_attendu in articles_vus else None


def recall_at_k(rangs: list[int | None], k: int) -> float:
    return sum(1 for r in rangs if r is not None and r <= k) / len(rangs) if rangs else 0.0


def mrr(rangs: list[int | None]) -> float:
    return statistics.mean((1 / r) if r else 0.0 for r in rangs) if rangs else 0.0


# ----------------------------------------------------------------- 1) génération des questions
PROMPT_QUESTION = """Voici un article scientifique.

Titre : {titre}
Résumé : {resume}

Écris UNE question précise, en anglais, dont la réponse se trouve dans ce résumé,
et qu'on ne pourrait pas confondre avec un autre article (mentionne la méthode ou le résultat précis,
mais PAS le titre). Réponds uniquement par la question."""


PROMPT_QUESTION_DIFFICILE = """Voici un article scientifique.

Titre : {titre}
Résumé : {resume}

Écris UNE question, en anglais, comme la poserait un chercheur qui NE CONNAÎT PAS cet article :
il connaît le problème, mais pas le nom de la méthode, du modèle, du jeu de données ni du benchmark.
La réponse doit se trouver dans ce résumé.
Interdit : le titre, les noms propres, les sigles et les mots inventés par les auteurs (par exemple {interdits}).
Décris l'idée avec des mots courants. Réponds uniquement par la question."""


# ----------------------------------------------------------------- mesure de la « fuite » (question trop facile)
def mots_rares(titre: str) -> set[str]:
    """Mots du titre qui désignent l'article presque à coup sûr : noms de méthodes, sigles, mots avec chiffres.
    Ex. 'Titans: Learning to Memorize' -> {'titans'} ; 'ERNIE-ViLG 2.0' -> {'ernie-vilg', 'ernie', 'vilg'}."""
    rares = set()
    avant_deux_points = titre.split(":")[0].strip() if ":" in titre else ""
    if avant_deux_points and len(avant_deux_points.split()) <= 2:      # 'Titans:', 'MapEval:', 'R-Debater:'
        rares.update(avant_deux_points.lower().split())
    for mot in re.findall(r"[A-Za-z][A-Za-z0-9\-]+", titre):
        if (any(c.isupper() for c in mot[1:]) or any(c.isdigit() for c in mot)) and len(mot) >= 3:
            rares.add(mot.lower())
            rares.update(m for m in mot.lower().split("-") if len(m) >= 3)
    return rares - {"llm", "llms", "nlp", "gpt", "bert", "ai"}       # sigles trop courants pour désigner un article


def fuite(question: str, titre: str) -> bool:
    """La question contient-elle un mot rare du titre (ce qui rend la recherche trop facile) ?"""
    mots = set(re.findall(r"[a-z0-9\-]+", question.lower()))
    mots |= {m for mot in mots for m in mot.split("-")}
    return bool(mots & mots_rares(titre))


def generer_questions(n: int, graine: int = 42, difficile: bool = False) -> list[dict]:
    articles = charger_articles()
    random.Random(graine + (1 if difficile else 0)).shuffle(articles)   # autres articles pour le jeu difficile
    fichier = FICHIER_DIFFICILES if difficile else FICHIER_QUESTIONS
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    # reprise : si le quota Groq a coupé une génération précédente, on garde ce qui existe déjà
    questions = json.loads(fichier.read_text(encoding="utf-8")) if difficile and fichier.exists() else []
    if questions:
        print(f"Reprise : {len(questions)} questions déjà écrites dans {fichier.name}")
    for article in articles[len(questions):n]:
        try:
            question = _ecrire_question(article, difficile)
        except Exception as erreur:
            if "429" not in str(erreur) and "rate_limit" not in str(erreur):
                raise
            print(f"Quota Groq atteint : {len(questions)} questions enregistrées. Relance la même commande plus tard pour continuer.")
            break
        questions.append({"id": len(questions) + 1, "question": question, "arxiv_id": article["arxiv_id"],
                          "titre": article["titre"], "fuite": fuite(question, article["titre"])})
        print(f"{len(questions):>3}. {'[fuite] ' if questions[-1]['fuite'] else ''}{question}")
        fichier.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")  # après CHAQUE question
    return questions


def _ecrire_question(article: dict, difficile: bool) -> str:
    if difficile:
        interdits = ", ".join(sorted(mots_rares(article["titre"]))) or "aucun"
        prompt = PROMPT_QUESTION_DIFFICILE.format(titre=article["titre"], resume=article["resume"], interdits=interdits)
    else:
        prompt = PROMPT_QUESTION.format(titre=article["titre"], resume=article["resume"])
    question = rag._generer(prompt).strip().strip('"')
    if difficile and fuite(question, article["titre"]):                 # une seconde chance si un nom a fuité
        question = rag._generer(prompt + "\nATTENTION : ta question précédente contenait un nom interdit.").strip().strip('"')
    return question


# ----------------------------------------------------------------- 2) évaluation
PROMPT_FIDELITE = """Tu évalues une réponse générée à partir de passages sources.

Passages :
{sources}

Réponse :
{reponse}

Note de 1 à 5 : à quel point chaque information de la réponse est-elle appuyée par les passages ?
5 = tout est appuyé, 1 = la réponse invente des informations. Réponds uniquement par le chiffre."""


def note_fidelite(resultat: dict) -> int | None:
    if not resultat["sources"]:
        return None
    texte = rag._generer(PROMPT_FIDELITE.format(sources=rag.formater_sources(resultat["sources"]), reponse=resultat["reponse"]),
                         juge=True)
    texte = re.sub(r"<think>.*?</think>", "", texte, flags=re.S)  # certains modèles (Qwen) écrivent leur réflexion
    chiffre = re.search(r"[1-5]", texte)
    return int(chiffre.group()) if chiffre else None


def evaluer(nb_generation: int = 20, difficile: bool = False) -> dict:
    fichier = FICHIER_DIFFICILES if difficile else FICHIER_QUESTIONS
    questions = json.loads(fichier.read_text(encoding="utf-8"))
    taux_fuite = round(sum(fuite(q["question"], q["titre"]) for q in questions) / len(questions), 3)

    # Récupération : toutes les questions
    rangs = []
    for q in questions:
        rangs.append(rang_article(rag.rechercher(q["question"], k=20), q["arxiv_id"]))
    recuperation = {f"Recall@{k}": round(recall_at_k(rangs, k), 3) for k in VALEURS_K}
    recuperation["MRR"] = round(mrr(rangs), 3)
    recuperation["questions avec un nom de l'article (fuite)"] = taux_fuite

    # Génération : un sous-ensemble
    print(f"Récupération ({len(questions)} questions) : {recuperation}")

    details = []
    for q in questions[:nb_generation]:
        try:
            r = rag.repondre(q["question"], k=5)
            fidelite = note_fidelite(r)
        except Exception as erreur:  # quota Groq atteint (erreur 429) : on garde ce qui est déjà calculé
            if "429" not in str(erreur) and "rate_limit" not in str(erreur):
                raise
            print(f"  Quota Groq atteint après {len(details)} questions : on s'arrête là et on enregistre.")
            break
        details.append({
            "question": q["question"],
            "arxiv_id_attendu": q["arxiv_id"],
            "articles_cites": sorted({p["arxiv_id"] for p in r["sources_citees"]}),
            "reponse": r["reponse"],
            "citation_correcte": any(p["arxiv_id"] == q["arxiv_id"] for p in r["sources_citees"]),
            "abstention": rag.PAS_DE_REPONSE in r["reponse"],
            "fidelite": fidelite,
        })
        print(f"  génération {len(details)}/{nb_generation}")
    # Abstention : questions hors sujet (la bonne réponse est « je ne trouve pas »)
    hors_sujet = []
    if FICHIER_HORS_SUJET.exists() and not difficile:
        for q in json.loads(FICHIER_HORS_SUJET.read_text(encoding="utf-8")):
            try:
                reponse = rag.repondre(q["question"], k=5)["reponse"]
            except Exception as erreur:
                if "429" not in str(erreur) and "rate_limit" not in str(erreur):
                    raise
                print(f"  Quota Groq atteint après {len(hors_sujet)} questions hors sujet.")
                break
            hors_sujet.append({"question": q["question"], "abstention": rag.PAS_DE_REPONSE in reponse, "reponse": reponse})
        print(f"  hors sujet : {sum(h['abstention'] for h in hors_sujet)}/{len(hors_sujet)} refus corrects")

    notes = [d["fidelite"] for d in details if d["fidelite"] is not None]
    generation = {
        "questions évaluées": len(details),
        "citation correcte": round(sum(d["citation_correcte"] for d in details) / len(details), 3) if details else 0,
        "abstention à tort (questions avec réponse, idéal 0)":
            round(sum(d["abstention"] for d in details) / len(details), 3) if details else 0,
        "abstention correcte (questions hors sujet, idéal 1)":
            round(sum(h["abstention"] for h in hors_sujet) / len(hors_sujet), 3) if hors_sujet else None,
        "fidélité moyenne (/5)": round(statistics.mean(notes), 2) if notes else None,
    }

    resultats = {"date": datetime.now().isoformat(timespec="seconds"), "jeu": "difficile" if difficile else "standard",
                 "nb_questions": len(questions),
                 "modele_embedding": config.EMBEDDING_MODEL, "modele_llm": config.LLM_MODEL,
                 "modele_juge": config.JUGE_MODEL, "index": config.COLLECTION,
                 "recuperation": recuperation, "generation": generation, "details_generation": details,
                 "details_hors_sujet": hors_sujet}
    nom = ("resultats_difficiles" if difficile else "resultats") + ("_complet" if config.TEXTE_COMPLET else "")
    precedent = config.EVAL_DIR / f"{nom}.json"
    if not details and precedent.exists():
        # quota Groq épuisé dès le début : on n'écrase pas une génération déjà mesurée
        ancien = json.loads(precedent.read_text(encoding="utf-8"))
        if ancien.get("generation", {}).get("questions évaluées"):
            print(f"  Aucune génération cette fois : on garde celle du {ancien['date']}.")
            resultats["generation"] = ancien["generation"]
            resultats["details_generation"] = ancien.get("details_generation", [])
    (config.EVAL_DIR / f"{nom}.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    (config.EVAL_DIR / f"{nom}.md").write_text(rapport_markdown(resultats), encoding="utf-8")
    return resultats


def comparer_index() -> str:
    """Récupération SANS LLM (donc sans quota Groq) : index des résumés vs index du texte complet."""
    from src import index
    lignes = ["| Jeu de questions | Index | Recall@1 | Recall@5 | Recall@10 | MRR |", "|---|---|---|---|---|---|"]
    for nom_jeu, fichier in (("standard", FICHIER_QUESTIONS), ("difficile", FICHIER_DIFFICILES)):
        if not fichier.exists():
            continue
        questions = json.loads(fichier.read_text(encoding="utf-8"))
        for nom_index, collection in (("résumés", "paper_library"), ("texte complet", "paper_library_complet")):
            if not index.client().collection_exists(collection):
                lignes.append(f"| {nom_jeu} | {nom_index} | (index absent) | | | |")
                continue
            config.COLLECTION = collection
            rangs = [rang_article(rag.rechercher(q["question"], k=20), q["arxiv_id"]) for q in questions]
            lignes.append(f"| {nom_jeu} ({len(questions)} q.) | {nom_index} | {recall_at_k(rangs, 1):.3f} | "
                          f"{recall_at_k(rangs, 5):.3f} | {recall_at_k(rangs, 10):.3f} | {mrr(rangs):.3f} |")
    tableau = "\n".join(lignes) + "\n"
    (config.EVAL_DIR / "comparaison_index.md").write_text("# Récupération : résumés vs texte complet\n\n" + tableau,
                                                         encoding="utf-8")
    return tableau


def rapport_markdown(r: dict) -> str:
    lignes = [f"# Résultats de l'évaluation, jeu {r.get('jeu', 'standard')} ({r['date']})", "",
              f"{r['nb_questions']} questions · embeddings : {r['modele_embedding']} · LLM : {r['modele_llm']}"
              f" · juge : {r.get('modele_juge', '-')}", "",
              "## Récupération", "", "| Métrique | Valeur |", "|---|---|"]
    lignes += [f"| {m} | {v} |" for m, v in r["recuperation"].items()]
    lignes += ["", "## Génération", "", "| Métrique | Valeur |", "|---|---|"]
    lignes += [f"| {m} | {v} |" for m, v in r["generation"].items()]
    return "\n".join(lignes) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark de la bibliothèque")
    sous = parser.add_subparsers(dest="commande", required=True)
    p_q = sous.add_parser("questions", help="générer les questions d'évaluation")
    p_q.add_argument("--n", type=int, default=60)
    p_q.add_argument("--difficile", action="store_true", help="questions sans le nom de la méthode")
    p_e = sous.add_parser("evaluer", help="calculer les métriques")
    p_e.add_argument("--generation", type=int, default=20, help="nombre de questions pour évaluer la génération")
    p_e.add_argument("--difficile", action="store_true", help="évaluer le jeu de questions difficiles")
    sous.add_parser("comparer", help="Recall/MRR : index des résumés vs index du texte complet (sans Groq)")
    args = parser.parse_args()

    if args.commande == "comparer":
        print(comparer_index())
    elif args.commande == "questions":
        questions = generer_questions(args.n, difficile=args.difficile)
        print(f"{len(questions)} questions, dont {sum(q['fuite'] for q in questions)} avec une fuite")
    else:
        print(rapport_markdown(evaluer(args.generation, difficile=args.difficile)))


if __name__ == "__main__":
    main()
