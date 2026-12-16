"""
Étape 1 — Collecte des articles arXiv.

1. On interroge l'API arXiv pour les articles d'une catégorie (par défaut cs.CL, le NLP).
2. On garde pour chaque article ses métadonnées : identifiant, titre, auteurs, année, thème...
3. On supprime les doublons (même identifiant arXiv, ou même titre).
4. On enregistre tout dans data/articles.json.

Relancer le script ajoute seulement les nouveaux articles : les anciens sont conservés.

Usage :
    python -m src.collecte --categorie cs.CL --max 240 --annees 2021-2026   # 40 articles par année
    python -m src.collecte --categorie cs.CL --max 200                       # les 200 plus récents
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime

from src.config import CATEGORIE_DEFAUT, DATA_DIR, FICHIER_ARTICLES, NB_ARTICLES_DEFAUT


def id_sans_version(entry_id: str) -> str:
    """'http://arxiv.org/abs/2401.01234v2' -> '2401.01234' (v1, v2... = versions du même article)."""
    court = entry_id.rsplit("/abs/", 1)[-1]
    return re.sub(r"v\d+$", "", court)


def titre_normalise(titre: str) -> str:
    """Titre en minuscules, sans ponctuation ni espaces multiples, pour comparer deux titres."""
    return re.sub(r"[^a-z0-9]+", " ", titre.lower()).strip()


def resultat_vers_article(resultat) -> dict:
    """Un résultat de la bibliothèque arxiv -> un dictionnaire simple avec les métadonnées utiles."""
    return {
        "arxiv_id": id_sans_version(resultat.entry_id),
        "titre": " ".join(resultat.title.split()),
        "auteurs": [auteur.name for auteur in resultat.authors],
        "annee": resultat.published.year,
        "date_publication": resultat.published.date().isoformat(),
        "theme": resultat.primary_category,
        "categories": list(resultat.categories),
        "resume": " ".join(resultat.summary.split()),
        "url": resultat.entry_id,
        "pdf_url": resultat.pdf_url,
        "date_collecte": datetime.now().isoformat(timespec="seconds"),
    }


def dedoublonner(articles: list[dict]) -> tuple[list[dict], int]:
    """Garde la première occurrence de chaque article. Renvoie (articles uniques, nombre de doublons)."""
    ids_vus, titres_vus = set(), set()
    uniques, doublons = [], 0
    for article in articles:
        titre = titre_normalise(article["titre"])
        if article["arxiv_id"] in ids_vus or titre in titres_vus:
            doublons += 1
            continue
        ids_vus.add(article["arxiv_id"])
        titres_vus.add(titre)
        uniques.append(article)
    return uniques, doublons


def charger_articles() -> list[dict]:
    if FICHIER_ARTICLES.exists():
        return json.loads(FICHIER_ARTICLES.read_text(encoding="utf-8"))
    return []


def enregistrer_articles(articles: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FICHIER_ARTICLES.write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")


def requete_arxiv(categorie: str, annee: int | None = None) -> str:
    """Requête arXiv : une catégorie, et éventuellement une année de soumission."""
    if annee is None:
        return f"cat:{categorie}"
    return f"cat:{categorie} AND submittedDate:[{annee}01010000 TO {annee}12312359]"


def repartir(nb_max: int, annees: list[int]) -> dict[int, int]:
    """Répartit le nombre d'articles entre les années, le plus également possible."""
    base, reste = divmod(nb_max, len(annees))
    return {annee: base + (1 if i < reste else 0) for i, annee in enumerate(annees)}


def collecter(categorie: str, nb_max: int, annees: list[int] | None = None) -> list[dict]:
    """Interroge arXiv. Sans années : les plus récents. Avec années : le même nombre d'articles par année."""
    import arxiv  # importé ici pour que les tests n'aient pas besoin d'internet

    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=3)  # 3 s entre les pages : règle d'arXiv
    plan = repartir(nb_max, annees) if annees else {None: nb_max}
    articles = []
    for annee, nombre in plan.items():
        recherche = arxiv.Search(query=requete_arxiv(categorie, annee), max_results=nombre,
                                 sort_by=arxiv.SortCriterion.SubmittedDate)
        articles += [resultat_vers_article(r) for r in client.results(recherche)]
        if annee:
            print(f"  {annee} : {nombre} articles demandés")
    return articles


def recuperer_article(arxiv_id: str) -> dict | None:
    """Récupère un seul article par son identifiant (sert à l'outil MCP add_paper)."""
    import arxiv

    resultats = list(arxiv.Client().results(arxiv.Search(id_list=[id_sans_version(arxiv_id)])))
    return resultat_vers_article(resultats[0]) if resultats else None


def ajouter_a_la_bibliotheque(article: dict) -> bool:
    """Ajoute un article au fichier s'il n'y est pas déjà. Renvoie True s'il a été ajouté."""
    anciens = charger_articles()
    tous, _ = dedoublonner(anciens + [article])
    if len(tous) == len(anciens):
        return False
    enregistrer_articles(tous)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Collecte des articles arXiv")
    parser.add_argument("--categorie", default=CATEGORIE_DEFAUT, help="catégorie arXiv, ex. cs.CL")
    parser.add_argument("--max", type=int, default=NB_ARTICLES_DEFAUT, help="nombre d'articles demandés")
    parser.add_argument("--annees", help="répartir les articles sur plusieurs années, ex. 2021-2026")
    args = parser.parse_args()
    annees = None
    if args.annees:
        debut, fin = (int(x) for x in args.annees.split("-"))
        annees = list(range(debut, fin + 1))

    anciens = charger_articles()
    print(f"Articles déjà dans la bibliothèque : {len(anciens)}")

    print(f"Collecte de {args.max} articles dans la catégorie {args.categorie}...")
    nouveaux = collecter(args.categorie, args.max, annees)
    print(f"Articles reçus d'arXiv : {len(nouveaux)}")

    # les anciens d'abord : en cas de doublon, on garde la version déjà enregistrée
    tous, doublons = dedoublonner(anciens + nouveaux)
    enregistrer_articles(tous)

    print(f"Doublons supprimés : {doublons}")
    print(f"Nouveaux articles ajoutés : {len(tous) - len(anciens)}")
    print(f"Total dans la bibliothèque : {len(tous)}  ->  {FICHIER_ARTICLES}")
    print("Articles par année :", dict(sorted(Counter(a['annee'] for a in tous).items())))


if __name__ == "__main__":
    main()
