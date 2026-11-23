"""Cap. 5: só BM25, só vetor, híbrido e híbrido reordenado, no mesmo gabarito."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bancada import CORPUS, carregar_corpus, cortar, medir_busca

trechos = [t for d in carregar_corpus(CORPUS) for t in cortar(d)]
for nome, r in medir_busca(trechos).items():
    print(f"{nome:20} recall@1={r['recall@1']} recall@5={r['recall@5']} MRR={r['mrr@10']} "
          f"fora do top 5={r['fora_do_top5']} ({r['ms_por_busca']} ms)")
