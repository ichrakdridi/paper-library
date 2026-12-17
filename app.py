"""
Étape 3 (suite) — Interface web (Streamlit) au-dessus du RAG.

Usage :
    streamlit run app.py
"""

import pandas as pd
import streamlit as st

from src import config, index, rag
from src.collecte import charger_articles


st.set_page_config(page_title="Scientific Paper Library", page_icon="📚", layout="wide")


@st.cache_resource
def ressources():
    """Ouvre Qdrant et MiniLM UNE SEULE FOIS, puis les garde en mémoire.

    Streamlit relance app.py à chaque clic : sans ce cache, il essaierait
    d'ouvrir data/qdrant une 2e fois alors que la 1re connexion tient le verrou.
    """
    return index.client(), index.embeddings()


client_qdrant, modele_embeddings = ressources()
index.configurer(client=client_qdrant, embeddings=modele_embeddings)

st.title("📚 Scientific Paper Library")
st.caption("Rechercher, résumer et comparer des articles arXiv, avec les passages sources cités.")

articles = charger_articles()
annees = sorted({a["annee"] for a in articles}) or [2026]

with st.sidebar:
    st.header("Filtres")
    annee_min, annee_max = st.select_slider("Années", options=annees, value=(annees[0], annees[-1]))
    auteur = st.text_input("Auteur (facultatif)") or None
    k = st.slider("Nombre de passages", 3, 10, 5)
    st.metric("Articles dans la bibliothèque", len(articles))

filtres = {"annee_min": annee_min, "annee_max": annee_max, "auteur": auteur}


def afficher(resultat: dict) -> None:
    st.markdown(resultat["reponse"])
    st.caption(f"Modèle : {config.LLM_MODEL}")
    if resultat["sources"]:
        with st.expander(f"Passages sources ({len(resultat['sources'])})"):
            for i, p in enumerate(resultat["sources"], 1):
                cite = "✅ cité" if p in resultat["sources_citees"] else ""
                st.markdown(f"**[{i}] {rag.citation(p)}** {cite} — [lien]({p['url']})  \n> {p['texte']}")


onglet_question, onglet_recherche, onglet_resume, onglet_comparer, onglet_biblio = st.tabs(
    ["💬 Poser une question", "🔎 Rechercher", "📝 Résumer", "⚖️ Comparer", "📚 Bibliothèque"])

with onglet_question:
    question = st.text_input("Ta question", placeholder="Which methods improve translation for low-resource languages?")
    if st.button("Répondre", type="primary") and question:
        with st.spinner("Recherche des passages et génération de la réponse..."):
            afficher(rag.repondre(question, k=k, **filtres))

with onglet_recherche:
    requete = st.text_input("Recherche", placeholder="retrieval-augmented generation")
    if requete:
        for p in rag.rechercher(requete, k=k, **filtres):
            st.markdown(f"**{p['titre']}** ({p['annee']}) — score {p['score']:.2f} — [arXiv:{p['arxiv_id']}]({p['url']})  \n"
                        f"_{', '.join(p['auteurs'][:4])}_  \n> {p['texte']}")

with onglet_resume:
    choix = st.radio("Résumer", ["Un article", "La collection ou un sujet"], horizontal=True)
    if choix == "Un article":
        titres = {f"{a['titre']} ({a['annee']})": a["arxiv_id"] for a in articles}
        titre = st.selectbox("Article", list(titres))
        if st.button("Résumer l'article") and titre:
            with st.spinner("Résumé en cours..."):
                afficher(rag.resumer_article(titres[titre]))
    else:
        sujet = st.text_input("Sujet (vide = toute la collection)") or None
        if st.button("Résumer la collection"):
            with st.spinner("Résumé en cours..."):
                afficher(rag.resumer_collection(sujet, **filtres))

with onglet_comparer:
    sujet = st.text_input("Sujet à comparer", placeholder="evaluation of large language models")
    nb = st.slider("Nombre d'articles", 2, 6, 4)
    if st.button("Comparer") and sujet:
        with st.spinner("Comparaison en cours..."):
            afficher(rag.comparer(sujet, nb_articles=nb))

with onglet_biblio:
    identifiant = st.text_input("Ajouter un article (identifiant arXiv, ex. 2401.01234)")
    if st.button("Ajouter") and identifiant:
        st.info(rag.ajouter_article(identifiant))
    st.dataframe(pd.DataFrame([{"Titre": a["titre"], "Année": a["annee"], "Auteurs": ", ".join(a["auteurs"][:3]),
                                "Thème": a["theme"], "arXiv": a["arxiv_id"]} for a in articles]),
                 width="stretch", hide_index=True)
