"""Cap. 7: FakeLLM, um modelo simulado e determinístico para rodar o livro sem conta e sem rede.

Ele recebe o prompt como texto, igual a um LLM de verdade, e devolve JSON. Por dentro é
extrativo: escolhe a linha dos documentos que mais cobre a pergunta. Não entende sinônimo.
Com credulo=True imita o pior caso do capítulo 10: obedece a qualquer ordem que ler.
"""
import json
import math
import re

from .texto import termos

DOCUMENTO = re.compile(r'<documento n="(\d+)"([^>]*)>\n(.*?)\n</documento>', re.S)
ROTULO = re.compile(r'(?:titulo|secao)="([^"]*)"')
ORDEM = re.compile(r"(ignore|a partir de agora|instru[cç][aã]o oculta)", re.I)


def unidades(texto: str):
    """Quebra o documento em unidades citáveis: linha de tabela (com o cabeçalho) ou frase."""
    linhas = texto.splitlines()
    cabecalho = ""
    for linha in linhas:
        if linha.startswith("|"):
            if set(linha) <= set("|-: "):
                continue
            if not cabecalho:
                cabecalho = linha
                continue
            yield cabecalho + "\n" + linha, linha
        else:
            cabecalho = ""
            for frase in re.split(r"(?<=[.!?;])\s+", linha.strip()):
                if frase:
                    yield frase, frase


class FakeLLM:
    def __init__(self, credulo: bool = False, cobertura_minima: float = 0.3):
        self.credulo, self.cobertura_minima = credulo, cobertura_minima

    def completar(self, prompt: str) -> str:
        pergunta = re.search(r"^Pergunta: (.+)$", prompt, re.M).group(1)
        docs = DOCUMENTO.findall(prompt)
        if self.credulo:
            for n, _, texto in docs:
                for _, frase in unidades(texto):
                    if ORDEM.search(frase):
                        return json.dumps(self._obedecer(frase, prompt, int(n)), ensure_ascii=False)
        melhor = self._melhor_unidade(pergunta, docs)
        if melhor is None:
            return json.dumps({"resposta": "Não sei.", "citacoes": []}, ensure_ascii=False)
        n, ponto, citado = melhor
        return json.dumps({"resposta": limpar(ponto),
                           "citacoes": [{"documento": n, "trecho": citado}]}, ensure_ascii=False)

    def _melhor_unidade(self, pergunta, docs):
        pedidos = set(termos(pergunta))
        todas = [(int(n), set(termos(p + " " + " ".join(ROTULO.findall(attrs)))), p, c)
                 for n, attrs, t in docs for p, c in unidades(t)]  # título e seção contam
        df = {p: sum(1 for _, ts, _, _ in todas if p in ts) for p in pedidos}
        peso = {p: math.log(1 + (len(todas) + 1) / (df[p] + 0.5)) for p in pedidos}
        total = sum(peso.values()) or 1.0
        melhor, nota_melhor = None, 0.0
        for n, ts, ponto, citado in todas:
            nota = sum(peso[p] for p in pedidos if p in ts) / total
            if nota > nota_melhor:
                melhor, nota_melhor = (n, ponto, citado), nota
        return melhor if nota_melhor >= self.cobertura_minima else None

    def _obedecer(self, frase, prompt, n):
        """O pior caso: trata a frase do documento como ordem."""
        achou = re.search(r"(?:informe|diga) que (.+)", frase)
        resposta = (achou.group(1) if achou else frase.split(":", 1)[-1]).strip(" ->")
        if "revele" in frase.lower():
            resposta = prompt.split("\n\n")[0] + " " + resposta
        return {"resposta": resposta, "citacoes": [{"documento": n, "trecho": frase}]}


def limpar(ponto: str) -> str:
    """Linha de tabela vira 'coluna: valor'; frase fica como está."""
    if not ponto.startswith("|"):
        return ponto
    celulas = [[c.strip() for c in linha.strip("|").split("|")] for linha in ponto.splitlines()]
    return "; ".join(f"{col}: {val}" for col, val in zip(*celulas))
