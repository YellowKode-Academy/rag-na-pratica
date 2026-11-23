"""Caps. 11 e 12: atualizar e remover documento; a API responde em teste."""
from fastapi.testclient import TestClient

from rag.api import criar_app
from rag.corpus import ler_documento
from rag.sistema import Sistema

from conftest import CORPUS

P04 = "Quanto paga de mensalidade quem tem mais de 65 anos?"
P22 = "Qual a idade das crianças aceitas no espaço de brincar?"


def test_atualizar_documento_muda_a_resposta(docs):
    s = Sistema(docs)
    assert "22,50" in s.perguntar(P04).texto
    assert s.atualizar(ler_documento(CORPUS / "versoes" / "tabela-taxas.v2.md")) == 3
    assert "26,00" in s.perguntar(P04).texto


def test_documento_igual_nao_e_reindexado(docs):
    s = Sistema(docs)
    versao = s.indice.versao
    assert s.atualizar(next(d for d in docs if d.id == "estatuto")) == 0
    assert s.indice.versao == versao


def test_remover_tira_da_busca(docs):
    s = Sistema(docs)
    assert "3 a 10 anos" in s.perguntar(P22).texto
    assert s.remover("espaco-brincar")
    assert all(t.doc != "espaco-brincar" for t in s.indice.trechos)
    assert all(t.doc != "espaco-brincar" for t in s.buscar(P22))
    assert "3 a 10 anos" not in s.perguntar(P22).texto


def test_api_responde_com_citacao_e_usa_cache(docs):
    cliente = TestClient(criar_app(Sistema(docs)))
    assert cliente.get("/saude").json()["ok"] is True
    r1 = cliente.post("/perguntar", json={"pergunta": "Qual é a chave Pix da cooperativa?"})
    assert r1.status_code == 200
    corpo = r1.json()
    assert "pix@coopvilasabia.exemplo" in corpo["resposta"] and corpo["cache"] is False
    assert corpo["citacoes"][0]["doc"] == "faq-pagamentos"
    r2 = cliente.post("/perguntar", json={"pergunta": "qual é a chave pix da cooperativa"})
    assert r2.json()["cache"] is True


def test_api_recusa_pergunta_vazia_e_diz_nao_sei(docs):
    app = criar_app(Sistema(docs))
    cliente = TestClient(app)
    assert cliente.post("/perguntar", json={"pergunta": "?"}).status_code == 422
    assert cliente.post("/perguntar", json={"pergunta": "Qual é a capital da Austrália?"}).json()["nao_sei"]
    assert app.state.log[-1]["motivo"] == "cobertura 0.00 e BM25 0.0 baixos"


def test_cache_nao_serve_resposta_velha_depois_de_atualizar(docs):
    s = Sistema(docs)
    app = criar_app(s, preco_por_milhao=1.0)
    cliente = TestClient(app)
    assert "22,50" in cliente.post("/perguntar", json={"pergunta": P04}).json()["resposta"]
    s.atualizar(ler_documento(CORPUS / "versoes" / "tabela-taxas.v2.md"))
    depois = cliente.post("/perguntar", json={"pergunta": P04}).json()
    assert "26,00" in depois["resposta"] and depois["cache"] is False
    assert app.state.log[0]["tokens"] > 0 and app.state.log[0]["custo"] > 0
