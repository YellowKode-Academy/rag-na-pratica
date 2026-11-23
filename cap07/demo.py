"""Cap. 7: resposta com citação, e a conferência de que a citação existe."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from bancada import CORPUS, Sistema, carregar_corpus
from rag.citacao import citacao_existe

docs = carregar_corpus(CORPUS)
r = Sistema(docs).perguntar("Qual é a chave Pix da cooperativa?")
print(r.texto)
for c in r.citacoes:
    print(f"  fonte: {c.doc}, página {c.pagina}; existe no corpus: {citacao_existe(c, {d.id: d for d in docs})}")
