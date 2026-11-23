"""Experimento: embedding multilíngue (ONNX, CPU) contra BM25, LSA e híbrido, no mesmo corpus e gabarito.

Uso (na raiz do repositório):  python experimentos/embedding_multilingue/rodar.py
Não altera nada do livro. Os modelos ficam em experimentos/embedding_multilingue/modelos/ (ignorado pelo git;
baixe com baixar_modelos.py). Dependências: onnxruntime e tokenizers (já vêm com o chromadb), numpy.
"""
import json
import statistics
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent.parent
sys.path.insert(0, str(RAIZ / "final"))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from rag.avaliacao import avaliar, carregar_gabarito, primeira_posicao  # noqa: E402
from rag.bm25 import BM25  # noqa: E402
from rag.chunking import cortar  # noqa: E402
from rag.corpus import carregar_corpus  # noqa: E402
from rag.embeddings import LSA  # noqa: E402
from rag.hibrido import BuscaHibrida  # noqa: E402
from rag.vetores import BuscaVetorial  # noqa: E402

MODELOS = {
    "e5-small": ("multilingual-e5-small", "query: ", "passage: "),
    "paraphrase-MiniLM": ("paraphrase-multilingual-MiniLM-L12-v2", "", ""),
}


class ONNXEmbed:
    """Mean pooling + normalização, como o sentence-transformers faz. Consulta e passagem têm prefixos próprios."""

    def __init__(self, pasta, prefixo_q, prefixo_p):
        base = AQUI / "modelos" / pasta
        self.tok = Tokenizer.from_file(str(base / "tokenizer.json"))
        self.maximo = json.loads((base / "sentence_bert_config.json").read_text())["max_seq_length"]
        self.tok.enable_truncation(max_length=self.maximo)
        self.tok.enable_padding()
        self.pq, self.pp = prefixo_q, prefixo_p
        self.sessao = ort.InferenceSession(str(base / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"])
        self.entradas = {i.name for i in self.sessao.get_inputs()}
        self.tamanho_mb = round((base / "onnx" / "model.onnx").stat().st_size / 2**20, 1)

    def _lote(self, textos):
        enc = self.tok.encode_batch(textos)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.entradas:
            feeds["token_type_ids"] = np.zeros_like(ids)
        h = self.sessao.run(None, feeds)[0]
        v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def embutir_com(self, textos, prefixo, lote=16):
        textos = [prefixo + t for t in textos]
        return np.vstack([self._lote(textos[i:i + lote]) for i in range(0, len(textos), lote)])


class ModeloBusca:
    """Passagens (o corpus) usam o prefixo de passagem; consultas, o de consulta."""

    def __init__(self, emb):
        self.emb = emb

    def embutir(self, textos):
        return self.emb.embutir_com(textos, self.emb.pp)

    def embutir_consulta(self, textos):
        return self.emb.embutir_com(textos, self.emb.pq)


class BuscaVetorialQ(BuscaVetorial):
    """Igual à do livro, mas a consulta passa por embutir_consulta (prefixo 'query: ' no e5)."""

    def buscar(self, consulta, k=5):
        q = self.modelo.embutir_consulta([consulta])[0]
        notas = self.matriz @ q
        ordem = np.argsort(-notas, kind="stable")[:k]
        return [(int(i), float(notas[i])) for i in ordem]


def ms_por_consulta(busca, perguntas, rodadas=5):
    busca.buscar(perguntas[0], 5)
    t = []
    for _ in range(rodadas):
        ini = time.perf_counter()
        for p in perguntas:
            busca.buscar(p, 5)
        t.append((time.perf_counter() - ini) * 1000 / len(perguntas))
    return round(statistics.median(t), 3)


def melhor_nota(busca, perguntas):
    return [(busca.buscar(p, 1) or [(0, 0.0)])[0][1] for p in perguntas]  # BM25 devolve lista vazia sem termo em comum


def auc(dentro, fora):
    return sum((d > f) + 0.5 * (d == f) for d in dentro for f in fora) / (len(dentro) * len(fora))


def resumo_notas(busca, dentro, fora):
    d, f = melhor_nota(busca, dentro), melhor_nota(busca, fora)
    return {"dentro_min": round(min(d), 3), "dentro_media": round(statistics.mean(d), 3),
            "fora_media": round(statistics.mean(f), 3), "fora_max": round(max(f), 3),
            "folga_min_dentro_menos_max_fora": round(min(d) - max(f), 3), "auc": round(auc(d, f), 3)}


def main():
    gab = carregar_gabarito(RAIZ / "gabarito" / "perguntas.json")
    perguntas, fora = gab["perguntas"], [f["pergunta"] for f in gab["fora_do_escopo"]]
    par = json.loads((AQUI / "parafrases.json").read_text(encoding="utf-8"))["consultas"]
    trechos = [t for d in carregar_corpus(RAIZ / "corpus") for t in cortar(d)]
    textos = [t.para_indice() for t in trechos]
    dentro = [p["pergunta"] for p in perguntas]
    saida = {"trechos": len(trechos), "metodos": {}, "tempos": {}, "fora_do_escopo": {}, "parafrases": {}}

    ini = time.perf_counter()
    bm25 = BM25(textos)
    saida["tempos"]["BM25"] = {"indexacao_ms": round((time.perf_counter() - ini) * 1000, 1)}
    ini = time.perf_counter()
    lsa = BuscaVetorial(textos, LSA(64).treinar(textos))
    saida["tempos"]["LSA"] = {"indexacao_ms": round((time.perf_counter() - ini) * 1000, 1)}
    buscas = {"BM25": bm25, "LSA": lsa, "Híbrido BM25+LSA": BuscaHibrida(bm25, lsa)}

    for nome, (pasta, pq, pp) in MODELOS.items():
        ini = time.perf_counter()
        emb = ONNXEmbed(pasta, pq, pp)
        carga = (time.perf_counter() - ini) * 1000
        ini = time.perf_counter()
        vetor = BuscaVetorialQ(textos, ModeloBusca(emb))
        idx = (time.perf_counter() - ini) * 1000
        buscas[nome] = vetor
        buscas[f"Híbrido BM25+{nome}"] = BuscaHibrida(bm25, vetor)
        teto = sum(1 for e in emb.tok.encode_batch([emb.pp + t for t in textos]) if len(e.ids) >= emb.maximo)
        saida["tempos"][nome] = {"carga_modelo_ms": round(carga), "indexacao_ms": round(idx),
                                 "onnx_mb": emb.tamanho_mb, "max_tokens": emb.maximo,
                                 "trechos_no_teto_de_tokens": teto}

    for nome, busca in buscas.items():
        r = avaliar(busca, trechos, perguntas)
        pos = r["posicoes"]
        saida["metodos"][nome] = {
            "recall@1": round(sum(1 for p in pos.values() if p == 1) / len(pos), 3),
            "recall@5": round(sum(1 for p in pos.values() if p and p <= 5) / len(pos), 3),
            "mrr@10": round(r["mrr"], 3),
            "fora_do_top5": [i for i, p in pos.items() if not p or p > 5], "posicoes": pos}
        saida["tempos"].setdefault(nome, {})["consulta_ms"] = ms_por_consulta(busca, dentro)
        if nome in ("BM25", "LSA") or nome in MODELOS:
            saida["fora_do_escopo"][nome] = resumo_notas(busca, dentro, fora)
        saida["parafrases"][nome] = {
            q["id"]: primeira_posicao(busca.buscar(q["pergunta"], 10), trechos, q["esperados"]) for q in par}

    (AQUI / "resultado.json").write_text(json.dumps(saida, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(saida, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
