"""Cap. 4: busca por sentido. Similaridade de cosseno com numpy, e o mesmo contrato sobre o Chroma."""
import numpy as np


class BuscaVetorial:
    def __init__(self, textos: list[str], modelo, matriz=None):
        self.modelo = modelo
        # uma linha por trecho, já normalizada; o índice incremental passa a matriz pronta
        self.matriz = modelo.embutir(textos) if matriz is None else matriz

    def buscar(self, consulta: str, k: int = 5) -> list[tuple[int, float]]:
        q = self.modelo.embutir([consulta])[0]
        notas = self.matriz @ q  # cosseno, porque os vetores têm norma 1
        ordem = np.argsort(-notas, kind="stable")[:k]
        return [(int(i), float(notas[i])) for i in ordem]


class BuscaChroma:
    """Mesmo contrato de BuscaVetorial, guardando os vetores no Chroma (em memória)."""

    def __init__(self, textos: list[str], modelo, nome: str = "cooperativa"):
        import chromadb
        from chromadb.config import Settings

        self.modelo = modelo
        cliente = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        self.colecao = cliente.get_or_create_collection(
            name=nome, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})
        self.colecao.add(ids=[str(i) for i in range(len(textos))],
                         embeddings=modelo.embutir(textos).tolist(), documents=textos)

    def buscar(self, consulta: str, k: int = 5) -> list[tuple[int, float]]:
        q = self.modelo.embutir([consulta])[0].tolist()
        r = self.colecao.query(query_embeddings=[q], n_results=k)
        return [(int(i), 1 - d) for i, d in zip(r["ids"][0], r["distances"][0])]
