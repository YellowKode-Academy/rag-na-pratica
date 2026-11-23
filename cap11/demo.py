"""Cap. 11: atualizar e remover documento sem refazer o índice."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import json

from bancada import CORPUS, carregar_corpus, medir_atualizacao

print(json.dumps(medir_atualizacao(carregar_corpus(CORPUS)), ensure_ascii=False, indent=1))
