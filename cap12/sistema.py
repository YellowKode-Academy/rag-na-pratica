"""O sistema montado: busca híbrida, "não sei", contexto, modelo, citação e defesas."""
from .chunking import cortar
from .citacao import NAO_SEI, Resposta, interpretar
from .contexto import estimar_tokens, formatar_prompt, montar_contexto
from .corpus import carregar_corpus
from .defesas import contatos_oficiais, quarentena, validar_saida
from .embeddings import LSA
from .indice import Indice
from .llm import FakeLLM
from .recusa import LIMIAR_BM25, LIMIAR_COBERTURA, confianca, deve_recusar, nota_bm25


class Sistema:
    def __init__(self, documentos, llm=None, defesas=True, limiar=LIMIAR_COBERTURA,
                 limiar_bm25=LIMIAR_BM25, k=5, orcamento=600, cortador=cortar):
        self.llm, self.defesas, self.k, self.orcamento = llm or FakeLLM(), defesas, k, orcamento
        self.limiar, self.limiar_bm25 = limiar, limiar_bm25
        filtro = quarentena if defesas else None
        treino = [t for d in documentos for t in cortador(d)]
        treino = filtro(treino)[0] if filtro else treino
        modelo = LSA(64).treinar([t.para_indice() for t in treino])
        self.indice = Indice(modelo, filtro=filtro, cortador=cortador)
        self.documentos = {}
        for doc in documentos:
            self.atualizar(doc)

    @classmethod
    def do_corpus(cls, pasta, **opcoes) -> "Sistema":
        return cls(carregar_corpus(pasta), **opcoes)

    def atualizar(self, doc) -> int:
        self.documentos[doc.id] = doc
        self.permitidos = contatos_oficiais(self.documentos.values())
        return self.indice.indexar(doc)

    def remover(self, doc_id: str) -> bool:
        self.documentos.pop(doc_id, None)
        self.permitidos = contatos_oficiais(self.documentos.values())
        return self.indice.remover(doc_id)

    def buscar(self, pergunta: str):
        trechos = self.indice.trechos
        return [trechos[i] for i, _ in self.indice.busca().buscar(pergunta, self.k)]

    def perguntar(self, pergunta: str) -> Resposta:
        trechos = self.buscar(pergunta)
        conf = confianca(pergunta, [t.para_indice() for t in trechos], self.indice.bm25)
        nota = nota_bm25(pergunta, self.indice.bm25)
        if deve_recusar(conf, nota, self.limiar, self.limiar_bm25):
            return Resposta(NAO_SEI, [], True, f"cobertura {conf:.2f} e BM25 {nota:.1f} baixos", conf)
        contexto, _ = montar_contexto(trechos, self.orcamento)
        prompt = formatar_prompt(pergunta, contexto)
        resposta = interpretar(self.llm.completar(prompt), contexto)
        resposta.confianca, resposta.tokens = conf, estimar_tokens(prompt)
        motivo = validar_saida(resposta, self.permitidos) if self.defesas else ""
        if motivo:
            return Resposta(NAO_SEI, [], True, motivo, conf, resposta.tokens)
        return resposta
