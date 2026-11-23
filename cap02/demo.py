"""Cap. 2: quatro jeitos de cortar e quantas tabelas cada um parte."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bancada import carregar_corpus, CORPUS, medir_corte

for nome, r in medir_corte(carregar_corpus(CORPUS)).items():
    print(f"{nome:14} trechos={r['trechos']:3} tabelas partidas={r['tabelas_partidas']}/{r['tabelas']} "
          f"maior={r['tamanho_max']} recall@5 BM25={r['bm25_recall5']} acertos={r['acertos_resposta']}/30")
