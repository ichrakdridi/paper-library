"""Environnement de test sans internet : Qdrant en mémoire, embeddings factices, faux LLM."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from qdrant_client import QdrantClient

from src import index, rag

ARTICLES = [
    {"arxiv_id": "2401.00001", "titre": "Low-resource machine translation with back-translation",
     "auteurs": ["Amina Ben Ali", "John Smith"], "annee": 2024, "theme": "cs.CL",
     "resume": "We improve translation for low-resource languages using back-translation. BLEU improves by 3 points.",
     "url": "http://arxiv.org/abs/2401.00001v1", "date_publication": "2024-01-02"},
    {"arxiv_id": "2501.00002", "titre": "Retrieval-augmented generation for question answering",
     "auteurs": ["Marie Curie"], "annee": 2025, "theme": "cs.CL",
     "resume": "We combine a retriever and a generator. Answers cite their sources and hallucinations decrease.",
     "url": "http://arxiv.org/abs/2501.00002v1", "date_publication": "2025-01-03"},
]


@pytest.fixture
def bibliotheque(monkeypatch):
    index.configurer(QdrantClient(":memory:"), DeterministicFakeEmbedding(size=32))
    monkeypatch.setattr(rag, "charger_articles", lambda: ARTICLES)
    index.indexer(ARTICLES)
    yield
    index.configurer(None, None)
    rag.configurer_llm(None)


@pytest.fixture
def faux_llm():
    def _configurer(reponses):
        rag.configurer_llm(FakeListChatModel(responses=reponses))
    return _configurer
