"""Cap. 3: BM25 em uma pergunta e no gabarito inteiro."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bancada import PERGUNTAS, CORPUS, avaliar, carregar_corpus, cortar
from rag.bm25 import BM25

trechos = [t for d in carregar_corpus(CORPUS) for t in cortar(d)]
bm25 = BM25([t.para_indice() for t in trechos])
for i, nota in bm25.buscar("Quanto custa a mensalidade?", 5):
    print(f"{nota:5.2f}  {trechos[i].id}")
r = avaliar(bm25, trechos, PERGUNTAS)
print("recall@5 =", round(r["recall"], 3), " MRR =", round(r["mrr"], 3))
