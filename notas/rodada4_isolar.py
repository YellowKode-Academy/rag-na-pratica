"""Rodada 4 (revisão dos caps. 9 a 12, 23/nov/2026): reproduz a rodada 3 com o radical agressivo reconstruído.

O código do radical agressivo da rodada 3 não foi guardado. Esta versão (radical simples, depois tira
particípio "ad"/"id" e infinitivo "ar"/"er"/"ir") reproduz as quatro linhas de rodada3-isolar.txt:
mesmo recall, mesmo MRR, mesmos acertos e mesma lista de erros. Outras três variantes testadas
(tirar "ado", "ada", "ido", "ida" e os plurais antes do radical; exigir 4 letras de sobra) deram o mesmo.

Uso, na raiz do repositório:  python notas/rodada4_isolar.py   (grava notas/rodada4-isolar.txt)
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "final"))

import rag.sistema as S  # noqa: E402
import rag.texto as T  # noqa: E402
from rag.avaliacao import avaliar, carregar_gabarito  # noqa: E402
from rag.contexto import REGRAS, formatar_prompt  # noqa: E402
from rag.corpus import carregar_corpus  # noqa: E402

DOCS = carregar_corpus(RAIZ / "corpus")
PERGUNTAS = carregar_gabarito(RAIZ / "gabarito" / "perguntas.json")["perguntas"]
SIMPLES = T.radical


def agressivo(palavra: str) -> str:
    palavra = SIMPLES(palavra)
    for fim in ("ad", "id", "ar", "er", "ir"):
        if palavra.endswith(fim) and len(palavra) > len(fim) + 3:
            return palavra[: -len(fim)]
    return palavra


def sem_titulo(pergunta, trechos):
    blocos = [f'<documento n="{i}" fonte="{t.doc}" pagina="{t.pagina}">\n{t.texto}\n</documento>'
              for i, t in enumerate(trechos, start=1)]
    return REGRAS + "\n\n" + "\n\n".join(blocos) + f"\n\nPergunta: {pergunta}"


def medir():
    s = S.Sistema(DOCS)
    s.buscar("aquecimento")
    r = avaliar(s.indice.busca(), s.indice.trechos, PERGUNTAS)
    erros = [p["id"] for p in PERGUNTAS
             if p["deve_conter"].lower() not in s.perguntar(p["pergunta"]).texto.lower()]
    return f"busca {r['recall']:.3f} {r['mrr']:.3f} acerto {30 - len(erros)} erros {erros}"


def main():
    linhas = []
    for nome_r, rad in (("radical v1", SIMPLES), ("radical v2", agressivo)):
        for nome_t, fp in (("sem titulo", sem_titulo), ("com titulo", formatar_prompt)):
            T.radical, S.formatar_prompt = rad, fp
            linhas.append(f"{nome_r} {nome_t} {medir()}")
    T.radical, S.formatar_prompt = SIMPLES, formatar_prompt
    saida = "\n".join(linhas)
    (RAIZ / "notas" / "rodada4-isolar.txt").write_text(saida + "\n", encoding="utf-8")
    print(saida)


if __name__ == "__main__":
    main()
