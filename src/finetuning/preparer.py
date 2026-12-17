"""
Étape 7 (a) — Préparer les données du fine-tuning : des résumés structurés.

Objectif du sujet : « Generate structured paper summaries with a small model ».
Le grand modèle (Groq) écrit, pour chaque article, un résumé structuré en JSON :
    {"probleme": ..., "methode": ..., "resultats": ..., "limites": ...}
Ces paires (article -> résumé structuré) servent à entraîner un PETIT modèle (Qwen2.5-0.5B)
à faire la même chose : c'est de la distillation.

Usage :
    python -m src.finetuning.preparer --n 200
    -> data/finetuning/train.jsonl (80 %) et test.jsonl (20 %), à envoyer sur Google Colab
"""

import argparse
import json
import random

from pydantic import BaseModel, ValidationError

from src import config, rag
from src.collecte import charger_articles

INSTRUCTION = ("Summarize this scientific paper as JSON with exactly these keys: "
               "\"probleme\", \"methode\", \"resultats\", \"limites\". One or two sentences per key. "
               "If limitations are not mentioned, write \"non précisées\".")


class ResumeStructure(BaseModel):
    probleme: str
    methode: str
    resultats: str
    limites: str


def entree(article: dict) -> str:
    return f"Title: {article['titre']}\n\nAbstract: {article['resume']}"


def resume_professeur(article: dict) -> ResumeStructure | None:
    """Le grand modèle écrit le résumé de référence. None si sa réponse n'est pas un JSON valide."""
    texte = rag._generer(f"{INSTRUCTION}\nAnswer with the JSON only.\n\n{entree(article)}")
    texte = texte.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return ResumeStructure.model_validate_json(texte)
    except ValidationError:
        return None


def exemple(article: dict, resume: ResumeStructure) -> dict:
    """Format « conversation », celui qu'attend la bibliothèque d'entraînement (TRL)."""
    return {"arxiv_id": article["arxiv_id"], "messages": [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": entree(article)},
        {"role": "assistant", "content": resume.model_dump_json()},
    ]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()

    articles = charger_articles()
    random.Random(0).shuffle(articles)
    exemples = []
    for article in articles[:args.n]:
        resume = resume_professeur(article)
        if resume:
            exemples.append(exemple(article, resume))
        print(f"{len(exemples)} exemples valides / {articles.index(article) + 1} articles", end="\r")

    coupure = int(len(exemples) * 0.8)
    config.FINETUNING_DIR.mkdir(parents=True, exist_ok=True)
    for nom, lot in (("train", exemples[:coupure]), ("test", exemples[coupure:])):
        chemin = config.FINETUNING_DIR / f"{nom}.jsonl"
        chemin.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in lot) + "\n", encoding="utf-8")
        print(f"\n{nom} : {len(lot)} exemples -> {chemin}")


if __name__ == "__main__":
    main()
