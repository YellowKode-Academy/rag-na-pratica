"""Cap. 3: busca por palavra com BM25 (Robertson e Zaragoza, 2009)."""
import math
from collections import Counter

from .texto import termos


class BM25:
    def __init__(self, textos: list[str], k1: float = 1.2, b: float = 0.75, usar_radical=True):
        self.k1, self.b, self.usar_radical = k1, b, usar_radical
        self.docs = [Counter(termos(t, usar_radical)) for t in textos]
        self.tamanhos = [sum(d.values()) for d in self.docs]
        self.media = sum(self.tamanhos) / max(len(self.docs), 1)
        n = len(self.docs)
        df = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.idf_max = math.log(1 + (n + 0.5) / 0.5)  # peso de um termo que o corpus nunca viu

    def pontuar(self, consulta: str) -> list[float]:
        busca = termos(consulta, self.usar_radical)
        notas = []
        for doc, tam in zip(self.docs, self.tamanhos):
            norma = self.k1 * (1 - self.b + self.b * tam / self.media)
            notas.append(sum(self.idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + norma)
                             for t in busca if t in doc))
        return notas

    def buscar(self, consulta: str, k: int = 5) -> list[tuple[int, float]]:
        notas = self.pontuar(consulta)
        ordem = sorted(range(len(notas)), key=lambda i: -notas[i])
        return [(i, notas[i]) for i in ordem[:k] if notas[i] > 0]
