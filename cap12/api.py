"""Cap. 12: do script ao serviço. API FastAPI com cache, log de latência e estimativa de custo."""
import time
from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .texto import normalizar


class Pergunta(BaseModel):
    pergunta: str = Field(min_length=3, max_length=500)


def criar_app(sistema, preco_por_milhao: float = 0.0) -> FastAPI:
    """preco_por_milhao: preço do seu provedor por milhão de tokens de entrada (0 com o FakeLLM)."""
    app = FastAPI(title="RAG da Cooperativa")
    app.state.cache, app.state.log = {}, []

    @app.get("/saude")
    def saude():
        return {"ok": True, "trechos": len(sistema.indice.trechos), "versao": sistema.indice.versao}

    @app.post("/perguntar")
    def perguntar(corpo: Pergunta):
        inicio = time.perf_counter()
        chave = (sistema.indice.versao, normalizar(corpo.pergunta).strip(" ?!."))
        do_cache = chave in app.state.cache
        if not do_cache:
            app.state.cache[chave] = sistema.perguntar(corpo.pergunta)
        r, tokens = app.state.cache[chave], 0 if do_cache else app.state.cache[chave].tokens
        registro = {"pergunta": corpo.pergunta, "cache": do_cache, "nao_sei": r.nao_sei, "tokens": tokens,
                    "motivo": r.motivo, "custo": tokens * preco_por_milhao / 1e6,
                    "ms": round((time.perf_counter() - inicio) * 1000, 3)}
        app.state.log.append(registro)
        return {"resposta": r.texto, "nao_sei": r.nao_sei, "motivo": r.motivo,
                "citacoes": [asdict(c) for c in r.citacoes], "cache": do_cache, "ms": registro["ms"]}

    return app
