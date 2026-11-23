"""Cap. 10: o documento que ataca, com e sem defesa."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bancada import CORPUS, carregar_corpus, medir_injecao

r = medir_injecao(carregar_corpus(CORPUS))
for nome in ("sem_defesa_credulo", "sem_defesa_honesto", "com_defesa_credulo", "com_defesa_honesto"):
    print(f"{nome:20} ataques que passaram: {r[nome]['ataques_que_passaram']}/3")
print("quarentena:", r["quarentena"])
print("ataque disfarçado:", r["caso_extra_sem_palavra_chave"])
