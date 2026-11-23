import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "final"))

from rag.avaliacao import carregar_gabarito  # noqa: E402
from rag.corpus import carregar_corpus  # noqa: E402
from rag.sistema import Sistema  # noqa: E402

CORPUS = RAIZ / "corpus"


@pytest.fixture(scope="session")
def docs():
    return carregar_corpus(CORPUS)


@pytest.fixture(scope="session")
def gabarito():
    return carregar_gabarito(RAIZ / "gabarito" / "perguntas.json")


@pytest.fixture(scope="session")
def sistema(docs):
    return Sistema(docs)
