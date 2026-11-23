"""Cap. 9: a prova com gabarito. Recall@k e MRR medidos sobre o conjunto-gabarito."""
import json
from pathlib import Path


def carregar_gabarito(caminho) -> dict:
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def relevante(trecho, esperados: list[dict]) -> bool:
    return any(trecho.doc == e["doc"] and trecho.pagina == e["pagina"] for e in esperados)


def primeira_posicao(resultado, trechos, esperados) -> int | None:
    """Posição (1, 2, 3...) do primeiro trecho da página certa, ou None."""
    for posicao, (indice, _) in enumerate(resultado, start=1):
        if relevante(trechos[indice], esperados):
            return posicao
    return None


def avaliar(busca, trechos, perguntas, k: int = 5, profundidade: int = 10) -> dict:
    """recall@k: fração das perguntas com a página certa entre os k primeiros.
    MRR: média de 1/posição da primeira página certa (0 se não veio até a profundidade)."""
    posicoes = [primeira_posicao(busca.buscar(p["pergunta"], profundidade), trechos, p["esperados"])
                for p in perguntas]
    acertos = sum(1 for pos in posicoes if pos and pos <= k)
    inversos = [1 / pos if pos else 0.0 for pos in posicoes]
    return {"recall": acertos / len(perguntas), "mrr": sum(inversos) / len(perguntas),
            "posicoes": dict(zip((p["id"] for p in perguntas), posicoes))}
