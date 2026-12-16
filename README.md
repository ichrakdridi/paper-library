# Scientific Paper Library

Assistant de recherche sur une bibliothèque d'articles arXiv (NLP, catégorie `cs.CL`) :
**rechercher** des articles, les **résumer** et **comparer** leurs résultats, en **citant toujours les passages sources**.

Projet du cours *AI Engineering* — sujet 4.

## Architecture

```
arXiv ──► collecte.py ──► data/articles.json ──► index.py ──► Qdrant (MiniLM)
           (doublons,         (titre, auteurs,       (passages +
           métadonnées)        année, thème)          métadonnées)
                                                          │
                                   rag.py : rechercher · répondre · résumer · comparer (Groq, citations [n])
                                                          │
                     ┌────────────────────┬───────────────┴───────────┬──────────────────────┐
                serveur_mcp.py         app.py                    evaluation.py        finetuning/
       add_paper · search_library    Streamlit           Recall@k · MRR · citations   petit modèle :
          · summarize_collection                          · fidélité (50+ questions)  résumés structurés
```

| Exigence du cours | Où |
|---|---|
| Gestion documentaire : RAG, métadonnées, citations | `src/index.py`, `src/rag.py` |
| Tool calling / MCP | `src/serveur_mcp.py`, `src/client_mcp.py` |
| LangChain | découpage, Qdrant, Groq (`langchain-*`) |
| Benchmarking récupération + génération | `src/evaluation.py` |
| Interface web | `app.py` (Streamlit) |
| Fine-tuning (optionnel) | `src/finetuning/preparer.py`, `finetuning/finetune_resumes.ipynb` |

## Installation

```bash
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt
copy .env.example .env           # puis mettre ta clé GROQ_API_KEY dans .env
python -m pytest -q              # tests sans internet
```

## Utilisation, étape par étape

```bash
# 1. Collecte : 200 articles arXiv, sans doublons, avec leurs métadonnées
python -m src.collecte --categorie cs.CL --max 240 --annees 2021-2026

# 2. Index : passages + vecteurs dans Qdrant (relancer après une collecte : seuls les nouveaux sont ajoutés)
python -m src.index

# 3. Serveur MCP : démonstration avec le client Python, ou avec l'inspecteur officiel
python -m src.client_mcp "low-resource machine translation"
mcp dev src/serveur_mcp.py

# 4. Interface web
streamlit run app.py

# 5. Évaluation : au moins 50 questions, puis les métriques
python -m src.evaluation questions --n 60
python -m src.evaluation evaluer --generation 20

# 6. Fine-tuning : préparer les données, puis ouvrir le notebook dans Google Colab (GPU)
python -m src.finetuning.preparer --n 200
```

Par défaut, Qdrant est une base locale (`data/qdrant`) : un seul programme peut l'ouvrir à la fois.
Pour utiliser Streamlit et le serveur MCP en même temps : `docker compose up -d`, puis `QDRANT_URL=http://localhost:6333` dans `.env`.

## Utiliser le serveur MCP dans Claude Desktop

Dans `claude_desktop_config.json` :

```json
{
  "mcpServers": {
    "paper-library": {
      "command": "C:\\Users\\user\\Desktop\\paper-library\\venv\\Scripts\\python.exe",
      "args": ["-m", "src.serveur_mcp"],
      "cwd": "C:\\Users\\user\\Desktop\\paper-library"
    }
  }
}
```

## Limites connues
- Les passages viennent des titres et résumés arXiv, pas du texte complet des PDF.
- Les questions d'évaluation sont générées par le LLM à partir d'un article : à relire, et elles favorisent la récupération de cet article précis.
- La note de fidélité est donnée par un LLM juge, pas par un humain.
