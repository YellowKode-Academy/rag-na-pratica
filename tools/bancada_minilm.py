"""[BANCADA] opcional: o embedding padrão do Chroma (all-MiniLM-L6-v2, ONNX) contra o LSA do livro.

Baixa o modelo na primeira execução (precisa de internet uma vez). Não faz parte da suíte de testes.
Uso: python tools/bancada_minilm.py
"""
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "final"))

import numpy as np  # noqa: E402
from chromadb.utils import embedding_functions  # noqa: E402

from rag.avaliacao import avaliar, carregar_gabarito  # noqa: E402
from rag.bm25 import BM25  # noqa: E402
from rag.chunking import cortar  # noqa: E402
from rag.corpus import carregar_corpus  # noqa: E402
from rag.hibrido import BuscaHibrida  # noqa: E402
from rag.vetores import BuscaVetorial  # noqa: E402


class MiniLM:
    def __init__(self):
        self.ef = embedding_functions.DefaultEmbeddingFunction()

    def embutir(self, textos):
        v = np.array(self.ef(list(textos)), dtype=float)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def main():
    perguntas = carregar_gabarito(RAIZ / "gabarito" / "perguntas.json")["perguntas"]
    trechos = [t for d in carregar_corpus(RAIZ / "corpus") for t in cortar(d)]
    textos = [t.para_indice() for t in trechos]
    inicio = time.perf_counter()
    vetor = BuscaVetorial(textos, MiniLM())
    ms = (time.perf_counter() - inicio) * 1000
    saida = {"modelo": "all-MiniLM-L6-v2 (DefaultEmbeddingFunction do Chroma)", "ms_embutir_corpus": round(ms, 1)}
    for nome, busca in (("vetor_minilm", vetor), ("hibrido_bm25_minilm", BuscaHibrida(BM25(textos), vetor))):
        r = avaliar(busca, trechos, perguntas)
        saida[nome] = {"recall@5": round(r["recall"], 3), "mrr@10": round(r["mrr"], 3),
                       "fora_do_top5": [i for i, p in r["posicoes"].items() if not p or p > 5]}
    destino = RAIZ / "resultados" / "bancada_minilm.json"
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(saida, ensure_ascii=False))


if __name__ == "__main__":
    main()
