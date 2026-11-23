"""Cap. 5: os dois porteiros. Fusão por posição (RRF, Cormack et al., 2009) e reordenação."""
from collections import defaultdict

from .texto import termos


def rrf(listas: list[list[tuple[int, float]]], k: int = 60, n: int = 5) -> list[tuple[int, float]]:
    """Soma 1/(k + posição) de cada lista. Usa só a posição: as notas não precisam ser comparáveis."""
    notas = defaultdict(float)
    for lista in listas:
        for posicao, (indice, _) in enumerate(lista, start=1):
            notas[indice] += 1 / (k + posicao)
    return sorted(notas.items(), key=lambda par: -par[1])[:n]


class BuscaHibrida:
    def __init__(self, *buscadores, profundidade: int = 20, k_rrf: int = 60):
        self.buscadores, self.profundidade, self.k_rrf = buscadores, profundidade, k_rrf

    def buscar(self, consulta: str, k: int = 5) -> list[tuple[int, float]]:
        listas = [b.buscar(consulta, self.profundidade) for b in self.buscadores]
        return rrf(listas, k=self.k_rrf, n=k)


def cobertura(consulta: str, texto: str, idf: dict, idf_max: float) -> float:
    """Que fração do peso da pergunta aparece no trecho. Termo nunca visto pesa o máximo."""
    pedidos = set(termos(consulta))
    presentes = set(termos(texto))
    total = sum(idf.get(t, idf_max) for t in pedidos)
    achado = sum(idf.get(t, idf_max) for t in pedidos if t in presentes)
    return achado / total if total else 0.0


class Reordenador:
    """Reordena os candidatos do híbrido pela cobertura da pergunta (sem modelo extra)."""

    def __init__(self, busca, textos: list[str], bm25, candidatos: int = 10):
        self.busca, self.textos, self.bm25, self.candidatos = busca, textos, bm25, candidatos

    def buscar(self, consulta: str, k: int = 5) -> list[tuple[int, float]]:
        base = self.busca.buscar(consulta, self.candidatos)
        notas = [(i, cobertura(consulta, self.textos[i], self.bm25.idf, self.bm25.idf_max) + nota)
                 for i, nota in base]
        return sorted(notas, key=lambda par: -par[1])[:k]
