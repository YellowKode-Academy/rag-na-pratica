"""Cap. 4: embeddings locais com LSA (TF-IDF reduzido por SVD). Roda offline, só com numpy.

Não é um modelo neural. É a técnica da análise semântica latente (Deerwester et al., 1990), que
só junta termos que andam juntos quando o SVD reduz a matriz. No corpus do livro não reduz: o SVD
entrega no máximo um eixo por trecho (63 na bancada, 60 no sistema), e com todos os eixos a ordem
é a do TF-IDF de termos e pedaços. Pedaços de 4 letras ajudam com plural e conjugação.
"""
import math
from collections import Counter

import numpy as np

from .texto import termos


class LSA:
    def __init__(self, dimensoes: int = 64):
        self.dimensoes = dimensoes

    def _atributos(self, texto: str) -> Counter:
        atributos = []
        for p in termos(texto):
            marcada = f"<{p}>"
            atributos.append(p)
            atributos += [marcada[i:i + 4] for i in range(len(marcada) - 3)]
        return Counter(atributos)

    def _tfidf(self, contagens: list[Counter]) -> np.ndarray:
        m = np.zeros((len(contagens), len(self.vocab)))
        for i, c in enumerate(contagens):
            for a, n in c.items():
                if a in self.vocab:
                    m[i, self.vocab[a]] = 1 + math.log(n)
        m *= self.idf
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    def treinar(self, textos: list[str]) -> "LSA":
        contagens = [self._atributos(t) for t in textos]
        self.vocab = {a: i for i, a in enumerate(sorted({a for c in contagens for a in c}))}
        df = np.zeros(len(self.vocab))
        for c in contagens:
            df[[self.vocab[a] for a in c]] += 1
        self.idf = np.log((1 + len(textos)) / (1 + df)) + 1
        _, _, vh = np.linalg.svd(self._tfidf(contagens), full_matrices=False)
        self.base = vh[: self.dimensoes].T  # cada coluna é um eixo do SVD
        return self

    def embutir(self, textos: list[str]) -> np.ndarray:
        v = self._tfidf([self._atributos(t) for t in textos]) @ self.base
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
