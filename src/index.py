"""
Étape 2 — Découpage en passages et index vectoriel Qdrant.

1. Chaque article (titre + résumé) est découpé en passages de ~600 caractères.
2. Chaque passage garde les métadonnées de son article : identifiant, titre, auteurs, année, thème.
   Ce sont elles qui permettent de filtrer (par année, par thème) et de citer la source.
3. MiniLM transforme chaque passage en vecteur, et Qdrant les stocke.

Chaque passage a un identifiant fixe (calculé à partir de l'article et du numéro du passage) :
réindexer un article remplace ses passages au lieu de créer des doublons.

Usage :
    python -m src.index           # indexe les articles qui ne sont pas encore dans Qdrant
"""

import atexit
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.collecte import charger_articles

_client = None
_embeddings = None


def configurer(client=None, embeddings=None) -> None:
    """Permet aux tests d'utiliser un Qdrant en mémoire et des embeddings factices."""
    global _client, _embeddings
    _client, _embeddings = client, embeddings


def embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _embeddings


def client():
    global _client
    if _client is None:
        from qdrant_client import QdrantClient
        if config.QDRANT_URL:
            _client = QdrantClient(url=config.QDRANT_URL)
        else:
            config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
            _client = QdrantClient(path=str(config.QDRANT_PATH))
    return _client


def fermer() -> None:
    """Ferme proprement la base Qdrant (libère le verrou du dossier data/qdrant)."""
    global _client
    if _client is not None:
        _client.close()
        _client = None


# fermeture automatique à la fin du programme, AVANT que Python ne s'arrête
# (sinon Qdrant essaie de se fermer trop tard et affiche « Exception ignored in ... »)
atexit.register(fermer)


def magasin():
    """La collection Qdrant vue par LangChain (créée au premier appel)."""
    from langchain_qdrant import QdrantVectorStore
    from qdrant_client import models

    if not client().collection_exists(config.COLLECTION):
        taille = len(embeddings().embed_query("test"))
        client().create_collection(
            config.COLLECTION,
            vectors_config=models.VectorParams(size=taille, distance=models.Distance.COSINE),
        )
    return QdrantVectorStore(client=client(), collection_name=config.COLLECTION, embedding=embeddings())


def id_passage(arxiv_id: str, numero: int) -> str:
    """Identifiant stable d'un passage : le même article donne toujours les mêmes identifiants."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"arxiv:{arxiv_id}#{numero}"))


def texte_a_indexer(article: dict) -> tuple[str, str]:
    """Titre + résumé ; en mode TEXTE_COMPLET, on y ajoute le texte du PDF s'il a été extrait."""
    texte = f"{article['titre']}\n\n{article['resume']}"
    if config.TEXTE_COMPLET:
        from src.texte_complet import texte_disponible
        complet = texte_disponible(article)
        if complet:
            return f"{texte}\n\n{complet}", "texte complet"
    return texte, "résumé"


def decouper(articles: list[dict]) -> tuple[list[Document], list[str]]:
    """Articles -> passages LangChain (texte + métadonnées) et leurs identifiants."""
    decoupeur = RecursiveCharacterTextSplitter(chunk_size=config.TAILLE_PASSAGE, chunk_overlap=config.CHEVAUCHEMENT)
    documents, ids = [], []
    for article in articles:
        texte, source = texte_a_indexer(article)
        for numero, morceau in enumerate(decoupeur.split_text(texte)):
            documents.append(Document(page_content=morceau, metadata={
                "arxiv_id": article["arxiv_id"],
                "titre": article["titre"],
                "auteurs": article["auteurs"],
                "annee": article["annee"],
                "theme": article["theme"],
                "url": article["url"],
                "passage": numero,
                "source": source,
            }))
            ids.append(id_passage(article["arxiv_id"], numero))
    return documents, ids


def indexer(articles: list[dict]) -> int:
    """Ajoute (ou remplace) les passages des articles dans Qdrant. Renvoie le nombre de passages."""
    documents, ids = decouper(articles)
    lot = 512                                  # par paquets : on voit la progression (texte complet = des milliers)
    for debut in range(0, len(documents), lot):
        magasin().add_documents(documents[debut:debut + lot], ids=ids[debut:debut + lot])
        if len(documents) > lot:
            print(f"  {min(debut + lot, len(documents))}/{len(documents)} passages indexés")
    return len(documents)


def articles_indexes() -> set[str]:
    """Identifiants des articles déjà présents dans Qdrant."""
    if not client().collection_exists(config.COLLECTION):
        return set()
    vus, suite = set(), None
    while True:
        points, suite = client().scroll(config.COLLECTION, limit=500, offset=suite, with_payload=True, with_vectors=False)
        vus.update(p.payload["metadata"]["arxiv_id"] for p in points)
        if suite is None:
            return vus


def main() -> None:
    articles = charger_articles()
    deja = articles_indexes()
    nouveaux = [a for a in articles if a["arxiv_id"] not in deja]
    print(f"Collection Qdrant : {config.COLLECTION}")
    print(f"Articles dans la bibliothèque : {len(articles)}, déjà indexés : {len(deja)}, à indexer : {len(nouveaux)}")
    nb = indexer(nouveaux)
    print(f"Passages ajoutés à Qdrant : {nb}")
    print(f"Total des articles indexés : {len(articles_indexes())}")


if __name__ == "__main__":
    main()
