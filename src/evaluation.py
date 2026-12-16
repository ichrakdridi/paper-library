"""
Étape 6 — Benchmark : évaluer la récupération ET la génération.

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

FICHIER_QUESTIONS = config.EVAL_DIR / "questions.json"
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


def generer_questions(n: int, graine: int = 42) -> list[dict]:
    articles = charger_articles()
    random.Random(graine).shuffle(articles)
    questions = []
    for article in articles[:n]:
        question = rag._generer(PROMPT_QUESTION.format(titre=article["titre"], resume=article["resume"]))
        questions.append({"id": len(questions) + 1, "question": question.strip().strip('"'),
                          "arxiv_id": article["arxiv_id"], "titre": article["titre"]})
        print(f"{len(questions):>3}. {questions[-1]['question']}")
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    FICHIER_QUESTIONS.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    return questions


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


def evaluer(nb_generation: int = 20) -> dict:
    questions = json.loads(FICHIER_QUESTIONS.read_text(encoding="utf-8"))

    # Récupération : toutes les questions
    rangs = []
    for q in questions:
        rangs.append(rang_article(rag.rechercher(q["question"], k=20), q["arxiv_id"]))
    recuperation = {f"Recall@{k}": round(recall_at_k(rangs, k), 3) for k in VALEURS_K}
    recuperation["MRR"] = round(mrr(rangs), 3)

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
    if FICHIER_HORS_SUJET.exists():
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

    resultats = {"date": datetime.now().isoformat(timespec="seconds"), "nb_questions": len(questions),
                 "modele_embedding": config.EMBEDDING_MODEL, "modele_llm": config.LLM_MODEL,
                 "modele_juge": config.JUGE_MODEL,
                 "recuperation": recuperation, "generation": generation, "details_generation": details,
                 "details_hors_sujet": hors_sujet}
    (config.EVAL_DIR / "resultats.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    (config.EVAL_DIR / "resultats.md").write_text(rapport_markdown(resultats), encoding="utf-8")
    return resultats


def rapport_markdown(r: dict) -> str:
    lignes = [f"# Résultats de l'évaluation ({r['date']})", "",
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
    p_e = sous.add_parser("evaluer", help="calculer les métriques")
    p_e.add_argument("--generation", type=int, default=20, help="nombre de questions pour évaluer la génération")
    args = parser.parse_args()

    if args.commande == "questions":
        print(f"{len(generer_questions(args.n))} questions -> {FICHIER_QUESTIONS}")
    else:
        print(rapport_markdown(evaluer(args.generation)))


if __name__ == "__main__":
    main()
