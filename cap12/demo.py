"""Cap. 12: a API em teste, sem subir servidor. Para subir: cd final && uvicorn servidor:app"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import json

from bancada import CORPUS, carregar_corpus, medir_api

print(json.dumps(medir_api(carregar_corpus(CORPUS)), ensure_ascii=False, indent=1))
