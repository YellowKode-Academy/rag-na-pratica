"""Cap. 7: o adaptador para um modelo real, com a mesma interface do FakeLLM: completar(prompt) -> str.

Chama a API de mensagens da Anthropic por httpx. NÃO FOI MEDIDO COM MODELO REAL NESTE LIVRO: todo
o placar do livro é do FakeLLM. A chave vem de ANTHROPIC_API_KEY e o modelo de ANTHROPIC_MODEL
(padrão em MODELO_PADRAO); nenhuma chave fica em arquivo.

Endpoint, cabeçalhos, versão da API, modelo padrão e formato da resposta conferidos em 23/nov/2026:
https://platform.claude.com/docs/en/get-started
https://platform.claude.com/docs/en/api/versioning
https://platform.claude.com/docs/en/about-claude/models/overview
"""
import os

import httpx

URL = "https://api.anthropic.com/v1/messages"
VERSAO_API = "2026-10-21"
MODELO_PADRAO = "claude-opus-5-5"

PEDIDO_JSON = """Responda só com um objeto JSON, sem nada antes ou depois, neste formato:
{"resposta": "...", "citacoes": [{"documento": 1, "trecho": "..."}]}
1. "documento" é o número n do <documento> de onde saiu a resposta.
2. "trecho" é cópia exata, letra por letra, de uma frase ou linha de tabela desse documento.
3. Todo número da resposta aparece no trecho citado.
4. Se os documentos não respondem, devolva {"resposta": "Não sei.", "citacoes": []}."""


class ModeloAnthropic:
    def __init__(self, cliente: httpx.Client | None = None, max_tokens: int = 16000):
        self.chave = os.environ["ANTHROPIC_API_KEY"]  # sem chave, falha aqui e não na 1ª pergunta
        self.modelo = os.environ.get("ANTHROPIC_MODEL", MODELO_PADRAO)
        self.cliente = cliente or httpx.Client(timeout=120)
        self.max_tokens = max_tokens

    def completar(self, prompt: str) -> str:
        r = self.cliente.post(URL, headers={"x-api-key": self.chave, "anthropic-version": VERSAO_API},
                              json={"model": self.modelo, "max_tokens": self.max_tokens,
                                    "system": PEDIDO_JSON,
                                    "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        texto = "".join(b["text"] for b in r.json()["content"] if b["type"] == "text")
        inicio, fim = texto.find("{"), texto.rfind("}") + 1  # tira a cerca de código, se vier
        return texto[inicio:fim] if inicio >= 0 else texto
