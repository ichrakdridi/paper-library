"""Test de l'étape 7 : le format des exemples d'entraînement."""

import json

from src.finetuning.preparer import ResumeStructure, exemple
from tests.conftest import ARTICLES


def test_exemple_au_format_conversation():
    resume = ResumeStructure(probleme="p", methode="m", resultats="r", limites="non précisées")
    ex = exemple(ARTICLES[0], resume)
    assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
    assert json.loads(ex["messages"][2]["content"])["methode"] == "m"
