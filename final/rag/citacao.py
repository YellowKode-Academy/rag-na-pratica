"""Cap. 7: citar a fonte. Lê o JSON do modelo e só aceita citação que existe no trecho enviado."""
import json
from dataclasses import dataclass, field

NAO_SEI = "Não sei."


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


def interpretar(bruto: str, trechos) -> Resposta:
    """Confere cada citação: o número do documento existe e o trecho está nele, letra por letra."""
    dados = json.loads(bruto)
    citacoes = []
    for c in dados.get("citacoes", []):
        n, trecho = c.get("documento"), c.get("trecho", "")
        if isinstance(n, int) and 1 <= n <= len(trechos) and trecho and trecho in trechos[n - 1].texto:
            citacoes.append(Citacao(trechos[n - 1].doc, trechos[n - 1].pagina, trecho))
    nao_sei = dados.get("resposta", "").strip().lower().startswith("não sei")
    if not nao_sei and not citacoes:
        return Resposta(NAO_SEI, [], True, "resposta sem citação válida")
    return Resposta(dados["resposta"], citacoes, nao_sei)


def citacao_existe(citacao: Citacao, documentos: dict) -> bool:
    """A prova do capítulo: o trecho citado está na página citada do documento original."""
    doc = documentos.get(citacao.doc)
    return bool(doc) and citacao.trecho in doc.paginas.get(citacao.pagina, "")
