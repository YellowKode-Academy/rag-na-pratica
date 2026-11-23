"""Cap. 9: o placar com gabarito do sistema completo."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bancada import CORPUS, Sistema, carregar_corpus, medir_respostas

docs = carregar_corpus(CORPUS)
r = medir_respostas(Sistema(docs), docs)
print(f"acertos {r['acertos']}/30, citações válidas {r['citacoes_validas']}/{r['citacoes']}, "
      f"fora do escopo recusadas {r['fora_recusadas']}/5")
for linha in r["linhas"]:
    if not linha["acerto"]:
        print("  errou", linha["id"], linha["resposta"][:80])
