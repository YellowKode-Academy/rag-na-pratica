"""Cap. 11: atualizar sem refazer tudo. Só o documento que mudou é recortado e embutido de novo."""
import hashlib
import json

import numpy as np

from .bm25 import BM25
from .chunking import cortar
from .hibrido import BuscaHibrida
from .vetores import BuscaVetorial


def assinatura(doc) -> str:
    conteudo = json.dumps(doc.paginas, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(conteudo.encode("utf-8")).hexdigest()


class Indice:
    def __init__(self, modelo, limite: int = 500, filtro=None, cortador=cortar):
        self.modelo, self.limite, self.filtro, self.cortador = modelo, limite, filtro, cortador
        self.por_doc, self.vetores, self.assinaturas = {}, {}, {}
        self.quarentena, self.versao, self._busca = {}, 0, None

    def indexar(self, doc) -> int:
        """Devolve quantos trechos foram embutidos (0 se o documento não mudou)."""
        if self.assinaturas.get(doc.id) == assinatura(doc):
            return 0
        trechos, suspeitos = self.cortador(doc, self.limite), []
        if self.filtro:
            trechos, suspeitos = self.filtro(trechos)
        self.por_doc[doc.id], self.quarentena[doc.id] = trechos, suspeitos
        textos = [t.para_indice() for t in trechos]
        self.vetores[doc.id] = self.modelo.embutir(textos) if textos else None
        self.assinaturas[doc.id] = assinatura(doc)
        self.versao, self._busca = self.versao + 1, None
        return len(trechos)

    def remover(self, doc_id: str) -> bool:
        if doc_id not in self.por_doc:
            return False
        for tabela in (self.por_doc, self.vetores, self.assinaturas, self.quarentena):
            tabela.pop(doc_id, None)
        self.versao, self._busca = self.versao + 1, None
        return True

    @property
    def trechos(self):
        return [t for doc_id in sorted(self.por_doc) for t in self.por_doc[doc_id]]

    def busca(self):
        """BM25 é refeito inteiro (barato); os vetores já calculados são só empilhados."""
        if self._busca is None:
            textos = [t.para_indice() for t in self.trechos]
            blocos = [self.vetores[d] for d in sorted(self.por_doc) if self.vetores[d] is not None]
            self.bm25 = BM25(textos)
            vetorial = BuscaVetorial(textos, self.modelo, matriz=np.vstack(blocos))
            self._busca = BuscaHibrida(self.bm25, vetorial)
        return self._busca
