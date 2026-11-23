"""Cap. 1: o corpus da cooperativa inventada. Rode: python cap01/demo.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from rag.corpus import carregar_corpus

docs = carregar_corpus(Path(__file__).resolve().parents[1] / "corpus")
print(len(docs), "documentos,", sum(len(d.paginas) for d in docs), "páginas")
for d in docs[:5]:
    print(f"  {d.id} ({d.origem}, versão {d.versao}): {d.titulo}, {len(d.paginas)} pág.")
