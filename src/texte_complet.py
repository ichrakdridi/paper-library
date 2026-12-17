"""
Expérience — indexer le TEXTE COMPLET des articles (PDF) au lieu du seul titre + résumé.

Pourquoi : le résumé contient le problème, la méthode et le résultat principal, mais pas les détails
(jeux de données, tableaux, chiffres secondaires). Avec le texte complet, le RAG peut répondre à ces
questions ; en contrepartie, il y a beaucoup plus de passages, donc la recherche est plus difficile.

On change UNE seule chose : le texte découpé. Même modèle d'embeddings, même taille de passage,
même LLM. L'index « résumés » n'est pas touché : le texte complet va dans une AUTRE collection Qdrant
(paper_library_complet), pour pouvoir comparer les deux.

Usage :
    python -m src.texte_complet                       # 1) télécharge les PDF et extrait le texte (reprise automatique)
    $env:TEXTE_COMPLET="1"; python -m src.index       # 2) index du texte complet (collection séparée)
    python -m src.evaluation comparer                  # 3) Recall / MRR : résumés vs texte complet (sans Groq)
    $env:TEXTE_COMPLET="1"; streamlit run app.py      #    (optionnel) l'interface sur le texte complet
"""

import re
import time
import urllib.request
from pathlib import Path

from src import config
from src.collecte import charger_articles

PAUSE_SECONDES = 3          # arXiv demande de ne pas enchaîner les téléchargements trop vite
MAX_CARACTERES = 60_000     # ~15 pages : on garde le cœur de l'article, pas les annexes interminables


def fichier_texte(arxiv_id: str) -> Path:
    return config.TEXTES_DIR / f"{arxiv_id.replace('/', '_')}.txt"


def nettoyer(texte: str) -> str:
    """Texte brut d'un PDF -> texte lisible : mots coupés recollés, références retirées, espaces normalisés."""
    texte = texte.replace("\x00", "")
    texte = re.sub(r"\(cid:\d+\)", "", texte)                 # caractères que le PDF n'a pas su décoder
    texte = re.sub(r"(\w)-\n(\w)", r"\1\2", texte)            # « repre-\nsentation » -> « representation »
    # Bibliographie : on coupe au DERNIER titre « References » s'il est dans la seconde moitié du texte
    titres = list(re.finditer(r"\n\s*(?:\d+\s*)?(References|REFERENCES|Bibliography|BIBLIOGRAPHY)\s*\n", texte))
    if titres and titres[-1].start() > len(texte) * 0.5:
        texte = texte[:titres[-1].start()]
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n{2,}", "\n\n", texte)                    # paragraphes conservés
    texte = re.sub(r"(?<!\n)\n(?!\n)", " ", texte)              # retours à la ligne au milieu d'une phrase
    return texte.strip()[:MAX_CARACTERES]


def extraire_texte(chemin_pdf: Path) -> str:
    from pypdf import PdfReader
    pages = []
    for page in PdfReader(str(chemin_pdf)).pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:                                      # une page illisible ne doit pas bloquer l'article
            pages.append("")
    return "\n".join(pages)


def telecharger_pdf(article: dict, destination: Path) -> None:
    url = article.get("pdf_url") or f"https://arxiv.org/pdf/{article['arxiv_id']}"
    requete = urllib.request.Request(url, headers={"User-Agent": "paper-library (projet etudiant Tek-Up)"})
    with urllib.request.urlopen(requete, timeout=60) as reponse:
        destination.write_bytes(reponse.read())


def texte_disponible(article: dict) -> str | None:
    """Texte complet déjà extrait pour cet article, sinon None."""
    chemin = fichier_texte(article["arxiv_id"])
    return chemin.read_text(encoding="utf-8") if chemin.exists() else None


def main() -> None:
    config.TEXTES_DIR.mkdir(parents=True, exist_ok=True)
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    articles = charger_articles()
    a_faire = [a for a in articles if not fichier_texte(a["arxiv_id"]).exists()]
    print(f"{len(articles)} articles, {len(articles) - len(a_faire)} textes déjà extraits, {len(a_faire)} à télécharger")
    echecs = []
    for i, article in enumerate(a_faire, 1):
        pdf = config.PDF_DIR / f"{article['arxiv_id'].replace('/', '_')}.pdf"
        try:
            telecharger_pdf(article, pdf)
            texte = nettoyer(extraire_texte(pdf))
            if len(texte) < 1000:
                raise ValueError("texte presque vide (PDF scanné ou illisible)")
            fichier_texte(article["arxiv_id"]).write_text(texte, encoding="utf-8")
            print(f"{i:>3}/{len(a_faire)} {article['arxiv_id']} : {len(texte):>6} caractères")
        except Exception as erreur:
            echecs.append(article["arxiv_id"])
            print(f"{i:>3}/{len(a_faire)} {article['arxiv_id']} : ÉCHEC ({erreur})")
        finally:
            pdf.unlink(missing_ok=True)                        # on garde le texte, pas le PDF (place disque)
        time.sleep(PAUSE_SECONDES)
    extraits = sum(1 for a in articles if fichier_texte(a["arxiv_id"]).exists())
    print(f"Terminé : {extraits}/{len(articles)} textes complets. Échecs : {len(echecs)} {echecs[:10]}")
    print("Les articles sans texte complet seront indexés avec leur résumé.")


if __name__ == "__main__":
    main()
