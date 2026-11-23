"""Caps. 3 a 5: BM25, vetor (LSA), híbrido. Os números vêm medidos, não afirmados."""
import pytest

from rag.avaliacao import avaliar
from rag.bm25 import BM25
from rag.chunking import cortar
from rag.embeddings import LSA
from rag.hibrido import BuscaHibrida, rrf
from rag.vetores import BuscaChroma, BuscaVetorial


@pytest.fixture(scope="module")
def modos(docs):
    trechos = [t for d in docs for t in cortar(d)]
    textos = [t.para_indice() for t in trechos]
    bm25 = BM25(textos)
    vetor = BuscaVetorial(textos, LSA(64).treinar(textos))
    return trechos, textos, {"bm25": bm25, "vetor": vetor, "hibrido": BuscaHibrida(bm25, vetor)}


def test_bm25_acha_palavra_exata():
    bm = BM25(["a mensalidade vence no dia 10", "o salão comporta 60 pessoas", "horta e composteira"])
    assert bm.buscar("mensalidade", 1)[0][0] == 0
    assert bm.buscar("bitcoin", 3) == []


def test_rrf_usa_so_a_posicao():
    assert rrf([[(7, 99.0), (3, 1.0)], [(3, 0.9), (7, 0.1)]], n=2)[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_recall_at_5_do_hibrido_passa_de_090(modos, gabarito):
    trechos, _, busca = modos
    assert avaliar(busca["hibrido"], trechos, gabarito["perguntas"])["recall"] >= 0.90


def test_comparacao_dos_tres_modos_medida(modos, gabarito):
    trechos, _, busca = modos
    r = {nome: avaliar(b, trechos, gabarito["perguntas"]) for nome, b in busca.items()}
    # o que a bancada mostrou neste corpus (RESULTADOS.md): o híbrido ganha por pouco
    assert r["hibrido"]["recall"] >= max(r["bm25"]["recall"], r["vetor"]["recall"])
    assert r["hibrido"]["mrr"] >= max(r["bm25"]["mrr"], r["vetor"]["mrr"])
    assert r["bm25"]["recall"] == pytest.approx(28 / 30)
    assert r["vetor"]["recall"] == pytest.approx(29 / 30)
    assert r["hibrido"]["recall"] == pytest.approx(29 / 30)


def test_pergunta_sem_palavra_em_comum_falha_nos_tres(modos, gabarito):
    """P01 pergunta 'durante a semana'; o documento diz 'segunda a sexta'. Nenhum modo acha."""
    trechos, _, busca = modos
    p01 = [p for p in gabarito["perguntas"] if p["id"] == "P01"]
    for b in busca.values():
        assert avaliar(b, trechos, p01)["recall"] == 0


def test_chroma_devolve_o_mesmo_top5_que_numpy(modos, gabarito):
    _, textos, busca = modos
    chroma = BuscaChroma(textos, busca["vetor"].modelo, nome="teste-cap04")
    for p in gabarito["perguntas"]:
        assert [i for i, _ in chroma.buscar(p["pergunta"])] == [i for i, _ in busca["vetor"].buscar(p["pergunta"])]
