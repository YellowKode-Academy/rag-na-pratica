"""Sobe a API do capítulo 12: uvicorn servidor:app (rodando dentro da pasta final/)."""
from pathlib import Path

from rag.api import criar_app
from rag.sistema import Sistema

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
app = criar_app(Sistema.do_corpus(CORPUS))
