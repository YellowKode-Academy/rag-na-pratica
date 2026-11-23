"""Cap. 2: cortar sem estragar. Três cortes ingênuos e o corte por estrutura, que nunca parte tabela."""
import re
from dataclasses import dataclass

from .corpus import Documento


@dataclass
class Trecho:
    id: str
    doc: str
    pagina: int
    titulo: str
    secao: str
    texto: str
    origem: str = "oficial"

    def para_indice(self) -> str:
        """O que vai para a busca: título e seção ajudam a achar o trecho."""
        return f"{self.titulo}. {self.secao}.\n{self.texto}"


def blocos(texto: str) -> list[tuple[str, str]]:
    """Divide a página em blocos: titulo, tabela, lista ou paragrafo."""
    saida = []
    for parte in re.split(r"\n\s*\n", texto.strip()):
        linhas = parte.strip().splitlines()
        if linhas[0].startswith("## "):
            saida.append(("titulo", linhas[0][3:].strip()))
            linhas = linhas[1:]
            if not linhas:
                continue
        if linhas[0].startswith("|"):
            tipo = "tabela"
        elif re.match(r"(- |\d+\. )", linhas[0]):
            tipo = "lista"
        else:
            tipo = "paragrafo"
        saida.append((tipo, "\n".join(linhas)))
    return saida


def agrupar(blocos_da_pagina, limite: int):
    """Junta blocos até o limite. Um bloco nunca é partido, mesmo se passar do limite."""
    secao, atual = None, []
    for tipo, conteudo in blocos_da_pagina:
        cabe = len("\n\n".join(atual + [conteudo])) <= limite
        if atual and (tipo == "titulo" or not cabe):
            yield secao, "\n\n".join(atual)
            atual = []
        if tipo == "titulo":
            secao = conteudo
        else:
            atual.append(conteudo)
    if atual:
        yield secao, "\n\n".join(atual)


def cortar(doc: Documento, limite: int = 500) -> list[Trecho]:
    """O corte do livro: por estrutura, com tabela e lista inteiras."""
    trechos = []
    for pagina, texto in doc.paginas.items():
        for i, (secao, corpo) in enumerate(agrupar(blocos(texto), limite)):
            trechos.append(Trecho(f"{doc.id}:p{pagina}:{i}", doc.id, pagina,
                                  doc.titulo, secao or doc.titulo, corpo, doc.origem))
    return trechos


# Cortes ingênuos, usados só para comparação no capítulo 2.

def _trechos(doc, pagina, pedacos):
    return [Trecho(f"{doc.id}:p{pagina}:{i}", doc.id, pagina, doc.titulo, doc.titulo, p, doc.origem)
            for i, p in enumerate(pedacos) if p.strip()]


def cortar_por_tamanho(doc: Documento, tamanho: int = 500, sobra: int = 50) -> list[Trecho]:
    """Janela fixa de caracteres com sobreposição: rápido e cego para a estrutura."""
    trechos = []
    for pagina, texto in doc.paginas.items():
        passo = tamanho - sobra
        pedacos = [texto[i:i + tamanho] for i in range(0, len(texto), passo)]
        trechos += _trechos(doc, pagina, pedacos)
    return trechos


def cortar_por_secao(doc: Documento, limite=None) -> list[Trecho]:
    """Um trecho por seção (##), sem limite de tamanho."""
    trechos = []
    for pagina, texto in doc.paginas.items():
        trechos += _trechos(doc, pagina, re.split(r"\n(?=## )", texto))
    return trechos


def cortar_por_sentenca(doc: Documento, limite: int = 500) -> list[Trecho]:
    """Agrupa frases até o limite. Não sabe o que é uma tabela."""
    trechos = []
    for pagina, texto in doc.paginas.items():
        pedacos, atual = [], ""
        for frase in re.split(r"(?<=[.!?;])\s+", texto):
            if atual and len(atual) + len(frase) > limite:
                pedacos.append(atual)
                atual = ""
            atual = f"{atual} {frase}".strip()
        trechos += _trechos(doc, pagina, pedacos + [atual])
    return trechos


def tabelas(doc: Documento) -> list[str]:
    """Todas as tabelas do documento, inteiras, para o teste do corte."""
    return [c for t in doc.paginas.values() for tipo, c in blocos(t) if tipo == "tabela"]
