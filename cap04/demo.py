"""Cap. 4: busca por sentido com LSA local, e o mesmo resultado guardado no Chroma."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bancada import CORPUS, PERGUNTAS, avaliar, carregar_corpus, cortar, medir_chroma
from rag.embeddings import LSA
from rag.vetores import BuscaVetorial

trechos = [t for d in carregar_corpus(CORPUS) for t in cortar(d)]
textos = [t.para_indice() for t in trechos]
vetor = BuscaVetorial(textos, LSA(64).treinar(textos))
r = avaliar(vetor, trechos, PERGUNTAS)
print("LSA 64 dim: recall@5 =", round(r["recall"], 3), " MRR =", round(r["mrr"], 3))
print("Chroma contra numpy:", medir_chroma(trechos))
