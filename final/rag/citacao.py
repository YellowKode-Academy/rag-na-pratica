"""Cap. 7: citar a fonte. Lê o JSON do modelo e só aceita citação que existe no trecho enviado.

Duas conferências além da existência. A citação precisa ter pelo menos MIN_TERMOS termos: uma
palavra solta, como "de", aparece em quase todo trecho e não prova nada. E todo número da resposta
precisa estar num trecho de onde saiu uma citação válida: isso pega o valor inventado, mas não pega
a palavra trocada ("foi cancelada" no lugar de "vence no dia 10") nem o número de outra linha do
mesmo trecho. Comparar o sentido da resposta com o da citação fica fora do alcance deste código.
"""
import json
import re
from dataclasses import dataclass, field

from .texto import termos

NAO_SEI = "Não sei."
MIN_TERMOS = 2
NUMERO = re.compile(r"\d+")


@dataclass
class Citacao:
    doc: str
    pagina: int
    trecho: str


@dataclass
class Resposta:
    texto: str
    citacoes: list[Citacao] = field(default_factory=list)
    nao_sei: bool = False
    motivo: str = ""
    confianca: float = 0.0
    tokens: int = 0


def numeros_apoiados(resposta: str, fontes: list[str]) -> bool:
    """Todo número da resposta aparece em algum dos trechos citados."""
    vistos = {n for texto in fontes for n in NUMERO.findall(texto)}
    return set(NUMERO.findall(resposta)) <= vistos


def interpretar(bruto: str, trechos) -> Resposta:
    """Confere cada citação: o documento existe, o trecho está nele e não é uma palavra solta."""
    dados = json.loads(bruto)
    citacoes, fontes = [], []
    for c in dados.get("citacoes", []):
        n, trecho = c.get("documento"), c.get("trecho", "")
        if (isinstance(n, int) and 1 <= n <= len(trechos) and len(termos(trecho)) >= MIN_TERMOS
                and trecho in trechos[n - 1].texto):
            citacoes.append(Citacao(trechos[n - 1].doc, trechos[n - 1].pagina, trecho))
            fontes.append(trechos[n - 1].texto)
    nao_sei = dados.get("resposta", "").strip().lower().startswith("não sei")
    if not nao_sei and not citacoes:
        return Resposta(NAO_SEI, [], True, "resposta sem citação válida")
    if not nao_sei and not numeros_apoiados(dados["resposta"], fontes):
        return Resposta(NAO_SEI, [], True, "número da resposta fora do trecho citado")
    return Resposta(dados["resposta"], citacoes, nao_sei)


def citacao_existe(citacao: Citacao, documentos: dict) -> bool:
    """A prova do capítulo: o trecho citado está na página citada do documento original."""
    doc = documentos.get(citacao.doc)
    return bool(doc) and citacao.trecho in doc.paginas.get(citacao.pagina, "")
