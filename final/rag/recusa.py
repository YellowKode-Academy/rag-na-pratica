"""Cap. 8: dizer "não sei". A decisão vem da busca, antes de gastar uma chamada ao modelo.

Dois sinais: a cobertura (que fração do peso da pergunta aparece no melhor trecho) e a nota
BM25 do primeiro colocado. Sozinho, nenhum separou as 35 perguntas do gabarito: no melhor
limiar da varredura, a cobertura erra 1 (com 0,25, responde a F04) e a nota BM25 erra 2 (com
5,0, recusa a P03 e a P13). Juntos, 0 erros (tools/bancada.py, medir_limiar). O cosseno do
vetor errou no mínimo 5 e não serviu para isso.
Atenção: a nota BM25 não é normalizada e muda com o tamanho do corpus. Recalibre ao crescer.
"""
from .hibrido import cobertura

LIMIAR_COBERTURA = 0.40
LIMIAR_BM25 = 5.5


def confianca(pergunta: str, textos: list[str], bm25) -> float:
    """A melhor cobertura da pergunta entre os trechos recuperados (0 a 1)."""
    return max((cobertura(pergunta, t, bm25.idf, bm25.idf_max) for t in textos), default=0.0)


def nota_bm25(pergunta: str, bm25) -> float:
    primeiro = bm25.buscar(pergunta, 1)
    return primeiro[0][1] if primeiro else 0.0


def deve_recusar(cob: float, nota: float, limiar_cob=LIMIAR_COBERTURA, limiar_nota=LIMIAR_BM25) -> bool:
    """Recusa só quando os dois sinais estão baixos ao mesmo tempo."""
    return cob < limiar_cob and nota < limiar_nota
