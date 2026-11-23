"""Cap. 7: o adaptador para modelo real. Os testes daqui não usam rede; o último só roda com chave e pedido."""
import json
import os
import re

import httpx
import pytest

from rag.citacao import citacao_existe
from rag.llm_real import MODELO_PADRAO, PEDIDO_JSON, URL, VERSAO_API, ModeloAnthropic
from rag.sistema import Sistema


def _cliente(responder, pedidos):
    def transporte(req):
        pedidos.append(req)
        return responder(req)
    return httpx.Client(transport=httpx.MockTransport(transporte))


def _resposta(texto):
    """Formato da API de mensagens: lista de blocos; o de pensamento vem antes do texto."""
    return httpx.Response(200, json={"type": "message", "role": "assistant", "stop_reason": "end_turn",
                                     "content": [{"type": "thinking", "thinking": ""},
                                                 {"type": "text", "text": texto}],
                                     "usage": {"input_tokens": 700, "output_tokens": 40}})


def test_modelo_real_monta_o_pedido_e_le_a_resposta(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "chave-de-teste")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    pedidos = []
    cercado = '```json\n{"resposta": "Não sei.", "citacoes": []}\n```'
    llm = ModeloAnthropic(cliente=_cliente(lambda req: _resposta(cercado), pedidos))
    saida = llm.completar("Pergunta: Qual é a capital da Austrália?")
    req = pedidos[0]
    assert req.method == "POST" and str(req.url) == URL == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "chave-de-teste"
    assert req.headers["anthropic-version"] == VERSAO_API == "2026-10-21"
    assert req.headers["content-type"] == "application/json"
    corpo = json.loads(req.content)
    assert corpo["model"] == MODELO_PADRAO and corpo["system"] == PEDIDO_JSON
    assert corpo["messages"] == [{"role": "user", "content": "Pergunta: Qual é a capital da Austrália?"}]
    assert json.loads(saida) == {"resposta": "Não sei.", "citacoes": []}


def test_modelo_vem_do_ambiente_e_a_chave_e_obrigatoria(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(KeyError):
        ModeloAnthropic()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "chave-de-teste")
    monkeypatch.setenv("ANTHROPIC_MODEL", "outro-modelo")
    assert ModeloAnthropic(cliente=httpx.Client()).modelo == "outro-modelo"


def test_erro_http_nao_vira_resposta(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "chave-de-teste")
    llm = ModeloAnthropic(cliente=_cliente(lambda req: httpx.Response(401, json={"type": "error"}), []))
    with pytest.raises(httpx.HTTPStatusError):
        llm.completar("Pergunta: x")


def test_sistema_aceita_o_modelo_real_no_lugar_do_fake(docs, monkeypatch):
    """Mesma interface: o Sistema monta o prompt, o adaptador o envia e a citação é conferida."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "chave-de-teste")
    linha = "| Mensalidade de manutenção | R$ 45,00 | mensal, vence no dia 10 |"

    def responder(req):
        prompt = json.loads(req.content)["messages"][0]["content"]
        n = re.search(r'<documento n="(\d+)" fonte="tabela-taxas" pagina="1"', prompt).group(1)
        return _resposta(json.dumps({"resposta": "A mensalidade é de R$ 45,00, com vencimento no dia 10.",
                                     "citacoes": [{"documento": int(n), "trecho": linha}]}))
    pedidos = []
    s = Sistema(docs, llm=ModeloAnthropic(cliente=_cliente(responder, pedidos)))
    r = s.perguntar("Quanto custa a mensalidade?")
    assert len(pedidos) == 1 and not r.nao_sei and "45,00" in r.texto
    assert r.citacoes[0].doc == "tabela-taxas" and r.citacoes[0].pagina == 1
    assert citacao_existe(r.citacoes[0], {d.id: d for d in docs})


@pytest.mark.skipif(not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("RAG_TESTE_REAL") == "1"),
                    reason="modelo real: precisa de ANTHROPIC_API_KEY e RAG_TESTE_REAL=1 (faz uma chamada paga)")
def test_modelo_real_de_verdade(docs):
    """Não medido no livro. Confere só a forma: resposta interpretável e citação que existe."""
    r = Sistema(docs, llm=ModeloAnthropic()).perguntar("Qual é a chave Pix da cooperativa?")
    assert r.nao_sei or all(citacao_existe(c, {d.id: d for d in docs}) for c in r.citacoes)
