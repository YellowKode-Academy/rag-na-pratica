"""Caps. 6 a 8: contexto, citação que existe e "não sei"."""
import json

from rag.chunking import Trecho
from rag.citacao import citacao_existe, interpretar
from rag.contexto import REGRAS, estimar_tokens, formatar_prompt, montar_contexto
from rag.recusa import confianca, deve_recusar, nota_bm25


def _trecho(texto, doc="d", pagina=1):
    return Trecho(f"{doc}:p{pagina}:0", doc, pagina, "Título", "Seção", texto)


def test_contexto_tira_duplicata_e_respeita_orcamento():
    a = _trecho("A mensalidade vence no dia 10 e custa R$ 45,00.")
    b = _trecho("A mensalidade vence no dia 10 e custa R$ 45,00!", doc="copia")
    c = _trecho("O salão comporta 60 pessoas. " * 20, doc="salao")
    escolhidos, estat = montar_contexto([a, b, c], orcamento=50)
    assert escolhidos == [a]
    assert estat["duplicata"] == 1 and estat["orcamento"] == 1
    assert estat["tokens"] <= 50 and estimar_tokens("abcd" * 10) == 10


def test_prompt_numera_as_fontes_e_traz_as_regras():
    prompt = formatar_prompt("Quanto custa?", [_trecho("x"), _trecho("y", doc="e")])
    assert prompt.startswith(REGRAS)
    assert '<documento n="2" fonte="e" pagina="1"' in prompt


def test_toda_citacao_aponta_para_trecho_do_corpus(sistema, docs, gabarito):
    por_id = {d.id: d for d in docs}
    total = 0
    for p in gabarito["perguntas"]:
        for c in sistema.perguntar(p["pergunta"]).citacoes:
            assert citacao_existe(c, por_id), (p["id"], c)
            total += 1
    assert total >= 25


def test_citacao_inventada_e_descartada():
    trechos = [_trecho("A mensalidade custa R$ 45,00.")]
    falsa = json.dumps({"resposta": "Custa R$ 30,00.", "citacoes": [{"documento": 1, "trecho": "custa R$ 30,00"}]})
    fora = json.dumps({"resposta": "Custa R$ 45,00.", "citacoes": [{"documento": 9, "trecho": "R$ 45,00"}]})
    curta = json.dumps({"resposta": "Custa R$ 45,00.", "citacoes": [{"documento": 1, "trecho": "mensalidade"}]})
    for bruto in (falsa, fora, curta):
        r = interpretar(bruto, trechos)
        assert r.nao_sei and r.motivo == "resposta sem citação válida"
    citada = [{"documento": 1, "trecho": "A mensalidade custa R$ 45,00."}]
    inventada = json.dumps({"resposta": "A mensalidade custa R$ 99,00.", "citacoes": citada})
    assert interpretar(inventada, trechos).motivo == "número da resposta fora do trecho citado"
    assert not interpretar(json.dumps({"resposta": "Custa R$ 45,00.", "citacoes": citada}), trechos).nao_sei


def test_perguntas_fora_do_escopo_recebem_nao_sei(sistema, gabarito):
    for f in gabarito["fora_do_escopo"]:
        r = sistema.perguntar(f["pergunta"])
        assert r.nao_sei and r.texto == "Não sei.", f["id"]


def test_regra_de_recusa_nao_barra_pergunta_do_gabarito(sistema, gabarito):
    for p in gabarito["perguntas"]:
        trechos = sistema.buscar(p["pergunta"])
        cob = confianca(p["pergunta"], [t.para_indice() for t in trechos], sistema.indice.bm25)
        assert not deve_recusar(cob, nota_bm25(p["pergunta"], sistema.indice.bm25)), p["id"]
