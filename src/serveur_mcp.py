"""
Étape 4 — Serveur MCP : les 3 outils demandés par le sujet.

MCP (Model Context Protocol) permet à n'importe quelle application d'IA (Claude Desktop,
un IDE, un agent...) d'utiliser nos fonctions comme des outils : le client voit la liste
des outils et leurs paramètres, puis appelle celui dont il a besoin.

Outils :
    add_paper            ajoute un article arXiv à la bibliothèque et l'indexe
    search_library       recherche les passages les plus proches d'une requête (filtres : année, auteur)
    summarize_collection résume la collection, ou ce qu'elle dit sur un sujet, avec citations

Lancement (le client le démarre lui-même, en "stdio") :
    python -m src.serveur_mcp
Test avec l'inspecteur officiel :
    mcp dev src/serveur_mcp.py
"""

import contextlib
import os
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from mcp.server.fastmcp import FastMCP

from src import index, rag


def log(message: str) -> None:
    """En MCP "stdio", stdout sert à parler au client : les messages de suivi vont sur stderr."""
    print(f"[serveur MCP] {message}", file=sys.stderr, flush=True)

mcp = FastMCP("paper-library")


@mcp.tool()
def add_paper(arxiv_id: str) -> str:
    """Add an arXiv paper to the library and index it. Example arxiv_id: '2401.01234'."""
    with contextlib.redirect_stdout(sys.stderr):
        return rag.ajouter_article(arxiv_id)


@mcp.tool()
def search_library(query: str, k: int = 5, year_min: int | None = None, year_max: int | None = None,
                   author: str | None = None) -> list[dict]:
    """Search the library. Returns the k most relevant passages with title, authors, year, arXiv id and score."""
    with contextlib.redirect_stdout(sys.stderr):
        passages = rag.rechercher(query, k=k, annee_min=year_min, annee_max=year_max, auteur=author)
    return [{"citation": rag.citation(p), "score": p["score"], "authors": p["auteurs"],
             "url": p["url"], "passage": p["texte"]} for p in passages]


@mcp.tool()
def summarize_collection(topic: str | None = None) -> str:
    """Summarize the main themes of the whole collection, or what it says about a topic, with cited sources."""
    with contextlib.redirect_stdout(sys.stderr):
        resultat = rag.resumer_collection(topic)
    sources = "\n".join(f"[{i}] {rag.citation(p)}" for i, p in enumerate(resultat["sources"], 1))
    return f"{resultat['reponse']}\n\nSources :\n{sources}"


if __name__ == "__main__":
    # On charge Qdrant et MiniLM AVANT d'accepter des requêtes : le premier appel d'outil sera rapide.
    debut = time.time()
    log("chargement de Qdrant et du modèle d'embeddings...")
    with contextlib.redirect_stdout(sys.stderr):
        index.client()
        index.embeddings().embed_query("test")
    log(f"prêt en {time.time() - debut:.0f} s")
    mcp.run()
