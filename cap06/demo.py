"""Cap. 6: orçamento do contexto e o perigo da versão dobrada."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import json

from bancada import CORPUS, Sistema, carregar_corpus, medir_contexto

docs = carregar_corpus(CORPUS)
print(json.dumps(medir_contexto(Sistema(docs), docs), ensure_ascii=False, indent=1))
