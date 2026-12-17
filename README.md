# Scientific Paper Library

Assistant de recherche sur une bibliothèque de **240 articles arXiv** (NLP, catégorie `cs.CL`, 40 par année de 2021 à 2026) :
**rechercher** des articles, les **résumer** et **comparer** leurs résultats, en **citant toujours les passages sources**.

Projet du cours *AI Engineering* (M. Nadjib Bendaoud) — sujet 4.
Réalisé par **Ichrak Dridi** et **Nour Abouda**, Tek-Up 2026/2027.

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
| Fine-tuning (optionnel) | préparé (`src/finetuning/`, notebook Colab), non réalisé |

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
# 1. Collecte : la collection utilisée (240 articles, 40 par année) est déjà fournie dans data/articles.json.
#    À relancer seulement pour reconstruire une nouvelle collection (les questions d'évaluation seraient alors à refaire) :
python -m src.collecte --categorie cs.CL --max 240 --annees 2021-2026

# 2. Index (obligatoire après un clone) : passages + vecteurs dans Qdrant (relancer après une collecte : seuls les nouveaux sont ajoutés)
python -m src.index

# 3. Serveur MCP : démonstration avec le client Python, ou avec l'inspecteur officiel
python -m src.client_mcp "low-resource machine translation"
mcp dev src/serveur_mcp.py

# 4. Interface web
streamlit run app.py

# 5. Évaluation : au moins 50 questions, puis les métriques
python -m src.evaluation questions --n 60
python -m src.evaluation evaluer --generation 20
# (quota Groq atteint ? même mesure avec un autre modèle : LLM_MODEL=openai/gpt-oss-120b dans le terminal)

# 6. (Optionnel, non réalisé) Fine-tuning : préparer les données, puis ouvrir le notebook dans Google Colab (GPU)
python -m src.finetuning.preparer --n 200
```

```bash
# 7. Benchmark « difficile » : questions sans le nom de la méthode (60 questions, génération évaluée sur toutes)
python -m src.evaluation questions --difficile --n 60
python -m src.evaluation evaluer --difficile --generation 60

# 8. Expérience « texte complet » : indexer le texte des PDF (collection Qdrant séparée), puis comparer
pip install pypdf
python -m src.texte_complet                 # télécharge les PDF et extrait le texte (~20-30 min, reprise automatique)
TEXTE_COMPLET=1 python -m src.index         # Windows : $env:TEXTE_COMPLET="1"; python -m src.index
python -m src.evaluation comparer           # Recall / MRR : résumés vs texte complet, sans appel à Groq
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

## Résultats

Mesurés le 16/12/2026 (`data/eval/resultats.md`). Embeddings : `all-MiniLM-L6-v2` · base : Qdrant (891 passages).

**Récupération** — 54 questions (60 générées par le LLM, 6 retirées à la relecture car trop vagues) :

| Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| 0,963 | 0,981 | 1,0 | 1,0 | 0,977 |

**Génération** — 20 questions · LLM : `openai/gpt-oss-120b` · juge : `qwen/qwen3.8-27b` (autre famille de modèles, pour éviter qu'un modèle se note lui-même) :

| Citation correcte | Fidélité (/5) | Abstention à tort (idéal 0) | Refus hors sujet (15 questions, idéal 1) |
|---|---|---|---|
| 0,95 | 4,95 | 0,05 | 1,0 |

Le premier benchmark donnait 0,60 de citations correctes, incohérent avec un Recall@5 de 1,0.
L'analyse des réponses a montré que le modèle écrivait aussi ses citations sous la forme `【2】`, que le code ne reconnaissait pas.
Après correction de `numeros_cites` (et un test unitaire), le score est passé à 0,95.

## Difficultés rencontrées
- **Verrou Qdrant local** : un seul programme peut ouvrir `data/qdrant`. Streamlit garde la connexion en cache (`st.cache_resource`) ; il faut arrêter Streamlit avant de lancer le serveur MCP (ou utiliser le serveur Qdrant Docker).
- **MCP en stdio** : stdout est réservé au protocole ; les messages des bibliothèques sont redirigés vers stderr.
- **Quota Groq** (100 requêtes/jour pour `gpt-oss-20b` en gratuit) : relances automatiques, arrêt propre en enregistrant les résultats partiels, juge sur un autre modèle.

## Limites connues
- Les questions générées contiennent souvent le nom de la méthode : la recherche est facilitée, le Recall est donc **optimiste**.
- Les passages viennent des titres et résumés arXiv, pas du texte complet des PDF.
- Les questions d'évaluation sont générées par le LLM à partir d'un article : à relire, et elles favorisent la récupération de cet article précis.
- La note de fidélité est donnée par un LLM juge, pas par un humain.
