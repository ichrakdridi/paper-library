"""Configuration centrale du projet : chemins et paramètres utilisés par toutes les étapes."""

import os
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")

# --- Données
DATA_DIR = RACINE / "data"
FICHIER_ARTICLES = DATA_DIR / "articles.json"
EVAL_DIR = DATA_DIR / "eval"
FINETUNING_DIR = DATA_DIR / "finetuning"

# --- Collecte : domaine arXiv de la bibliothèque (cs.CL = traitement du langage naturel)
CATEGORIE_DEFAUT = "cs.CL"
NB_ARTICLES_DEFAUT = 200

# --- Index vectoriel (Qdrant)
# QDRANT_URL défini (ex. http://localhost:6333) -> serveur Qdrant lancé avec Docker, comme dans le cours.
# Sinon -> base Qdrant locale dans data/qdrant (aucun serveur à lancer, mais un seul programme à la fois).
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_PATH = DATA_DIR / "qdrant"
COLLECTION = "paper_library"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TAILLE_PASSAGE = 600       # caractères par passage
CHEVAUCHEMENT = 100        # caractères partagés entre deux passages voisins

# --- LLM (Groq, comme dans le cours)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
# Juge de l'évaluation : un AUTRE modèle (évite qu'un modèle se note lui-même) avec un quota Groq plus large
JUGE_MODEL = os.getenv("JUGE_MODEL", "llama-3.1-8b-instant")
