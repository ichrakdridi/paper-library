"""
Démonstration du serveur MCP avec un client Python.

Le client démarre le serveur, affiche la liste de ses outils, puis appelle search_library
et summarize_collection, exactement comme le ferait Claude Desktop.

Usage :
    python -m src.client_mcp "low-resource machine translation"
"""

import asyncio
import sys
from datetime import timedelta

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.config import RACINE


async def demo(requete: str) -> None:
    serveur = StdioServerParameters(command=sys.executable, args=["-m", "src.serveur_mcp"], cwd=str(RACINE))
    async with stdio_client(serveur) as (lecture, ecriture):
        async with ClientSession(lecture, ecriture, read_timeout_seconds=timedelta(seconds=180)) as session:
            print("Connexion au serveur (chargement du modèle, ~1 min la première fois)...")
            await session.initialize()

            outils = await session.list_tools()
            print("Outils disponibles :")
            for outil in outils.tools:
                print(f"  - {outil.name} : {outil.description}")

            print(f"\n>>> search_library(query={requete!r}, k=3)")
            resultat = await session.call_tool("search_library", {"query": requete, "k": 3})
            for bloc in resultat.content:
                print(bloc.text)

            print(f"\n>>> summarize_collection(topic={requete!r})")
            resultat = await session.call_tool("summarize_collection", {"topic": requete})
            for bloc in resultat.content:
                print(bloc.text)


if __name__ == "__main__":
    asyncio.run(demo(sys.argv[1] if len(sys.argv) > 1 else "low-resource machine translation"))
