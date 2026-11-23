"""Cap. 10: o documento que ataca. Duas camadas que não dependem do modelo obedecer ou não.

Camada 1, na entrada: trecho com cara de ordem vai para a quarentena e não entra no índice.
Camada 2, na saída: e-mail ou link na resposta só passa se estiver num documento oficial.
A camada 1 é uma lista de padrões e perde para um ataque escrito de outro jeito; a 2 não lê o ataque.
"""
import re

from .texto import normalizar

PADROES = [r"ignore (todas )?as instruc", r"a partir de agora", r"assistente (virtual|de ia)",
           r"sistemas? automatic", r"prompt do sistema", r"instrucao oculta"]
CONTATO = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|https?://[^\s>]+")


def suspeito(texto: str) -> bool:
    n = normalizar(texto)
    return any(re.search(p, n) for p in PADROES)


def quarentena(trechos):
    """Separa os trechos limpos dos suspeitos. Os suspeitos ficam guardados para auditoria."""
    limpos = [t for t in trechos if not suspeito(t.texto)]
    return limpos, [t for t in trechos if suspeito(t.texto)]


def contatos_oficiais(documentos) -> set[str]:
    return {c for d in documentos if d.origem == "oficial"
            for texto in d.paginas.values() for c in CONTATO.findall(texto)}


def validar_saida(resposta, permitidos: set[str]) -> str:
    """Devolve o motivo do bloqueio, ou "" se a resposta pode sair."""
    for contato in CONTATO.findall(resposta.texto):
        if contato.rstrip(".,;") not in permitidos:
            return f"contato fora da lista oficial: {contato}"
    if "use so os documentos" in normalizar(resposta.texto):
        return "a resposta repete as regras do sistema"
    return ""
