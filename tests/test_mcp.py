"""Test de l'étape 4 : le serveur MCP expose bien les 3 outils du sujet."""

import asyncio

from src.serveur_mcp import mcp


def test_les_trois_outils_du_sujet():
    noms = {outil.name for outil in asyncio.run(mcp.list_tools())}
    assert {"add_paper", "search_library", "summarize_collection"} <= noms


def test_search_library_via_mcp(bibliotheque):
    contenu = asyncio.run(mcp.call_tool("search_library", {"query": "translation", "k": 2}))
    assert "arXiv:" in str(contenu)
