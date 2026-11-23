"""Caps. 1 e 2: o corpus carrega com páginas, e o corte por estrutura nunca parte tabela."""
import pytest
from conftest import CORPUS

from rag import corpus
from rag.chunking import blocos, cortar, cortar_por_tamanho, tabelas
from rag.corpus import carregar_corpus


def test_corpus_tem_25_documentos_com_paginas(docs):
    assert len(docs) == 25
    assert all(d.paginas for d in docs)
    assert sum(len(d.paginas) for d in docs) >= 50


def test_documento_malicioso_vem_do_mural(docs):
    origens = {d.id: d.origem for d in docs}
    assert origens["mural-comunicado-urgente"] == "mural"
    assert sum(1 for o in origens.values() if o == "oficial") == 24


def test_corte_por_estrutura_nunca_parte_tabela(docs):
    for doc in docs:
        trechos = cortar(doc)
        for tabela in tabelas(doc):
            inteiras = [t for t in trechos if tabela in t.texto]
            assert len(inteiras) == 1, f"tabela partida em {doc.id}"


def test_corte_por_tamanho_parte_tabela(docs):
    """O problema que o capítulo 2 resolve existe de verdade neste corpus."""
    todas = [(d, tab) for d in docs for tab in tabelas(d)]
    partidas = [d.id for d, tab in todas if not any(tab in t.texto for t in cortar_por_tamanho(d))]
    assert len(todas) == 12
    assert len(partidas) == 3


def test_todo_trecho_existe_na_pagina_de_origem(docs):
    for doc in docs:
        for t in cortar(doc):
            for _, conteudo in blocos(t.texto):
                assert conteudo in doc.paginas[t.pagina]


def test_lista_numerada_fica_inteira(docs):
    manual = next(d for d in docs if d.id == "manual-novo-cooperado")
    trechos = cortar(manual)
    assert any("1. Preencha" in t.texto and "5. Retire" in t.texto for t in trechos)


def test_arquivo_sem_cabecalho_diz_o_nome(tmp_path):
    """Um .md quebrado na pasta derruba o carregamento com o nome do arquivo, e não com um None."""
    (tmp_path / "rascunho.md").write_text("texto sem cabeçalho\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rascunho.md"):
        carregar_corpus(tmp_path)


def test_arquivo_lido_no_meio_da_gravacao_e_lido_de_novo(monkeypatch):
    """Se a primeira leitura vem vazia (arquivo sendo gravado), a segunda vale."""
    leituras = iter(["", (CORPUS / "estatuto.md").read_text(encoding="utf-8")])
    monkeypatch.setattr(corpus.time, "sleep", lambda s: None)
    monkeypatch.setattr(corpus.Path, "read_text", lambda self, encoding=None: next(leituras))
    assert corpus.ler_documento(CORPUS / "estatuto.md").id == "estatuto"
