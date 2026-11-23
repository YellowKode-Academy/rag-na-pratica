"""Cap. 8: os sinais de confiança e a regra de recusa."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bancada import CORPUS, carregar_corpus, medir_limiar

r = medir_limiar(carregar_corpus(CORPUS))
for regra, placar in r["tabela"].items():
    print(f"{regra:16} recusas indevidas={placar['recusas_indevidas']}/30 fora respondidas={placar['fora_respondidas']}/5")
print(r["margens"])
