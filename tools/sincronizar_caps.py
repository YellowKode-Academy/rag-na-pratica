"""Copia de final/rag/ para capNN/ os módulos que nascem em cada capítulo.

final/ é a fonte da verdade. O teste tests/test_capitulos.py confere que as cópias estão iguais.
Uso: python tools/sincronizar_caps.py
"""
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

MAPA = {
    "cap01": ["corpus.py"],
    "cap02": ["chunking.py"],
    "cap03": ["texto.py", "bm25.py"],
    "cap04": ["embeddings.py", "vetores.py"],
    "cap05": ["hibrido.py"],
    "cap06": ["contexto.py"],
    "cap07": ["llm.py", "citacao.py", "llm_real.py"],
    "cap08": ["recusa.py"],
    "cap09": ["avaliacao.py"],
    "cap10": ["defesas.py"],
    "cap11": ["indice.py"],
    "cap12": ["sistema.py", "api.py"],
}


def main():
    for cap, arquivos in MAPA.items():
        destino = RAIZ / cap
        destino.mkdir(exist_ok=True)
        for nome in arquivos:
            shutil.copyfile(RAIZ / "final" / "rag" / nome, destino / nome)
    print("capítulos sincronizados:", ", ".join(MAPA))


if __name__ == "__main__":
    main()
