# RAG na Prática com Python: repositório do livro

Código testado do livro **RAG na Prática com Python**, de Kelvin Baumhardt Biffi (série IA na Prática, YellowKode Academy). Um sistema de perguntas e respostas sobre documentos que cita a página de onde tirou a resposta, diz "não sei" quando não achou e tem um placar de testes que mostra se uma mudança melhorou ou piorou.

**Tudo roda offline e sem conta paga.** O modelo de linguagem é o `FakeLLM`, simulado e determinístico. Os embeddings são locais (LSA com numpy). A troca por um modelo real é o parâmetro `llm` do `Sistema`; o repositório traz um adaptador pronto, `final/rag/llm_real.py` (capítulo 7), **não medido com modelo real no livro** (ver a seção "Modelo real").

## A cooperativa é inventada

O corpus descreve a **Cooperativa Mutirão Vila Sabiá**, de Porto Anil. Cooperativa, cidade, bairros, endereços, e-mails (domínio `.exemplo`, que não existe) e números são inventados. Nenhuma empresa, pessoa ou marca real aparece. Pessoas são citadas só por número de matrícula.

## Requisitos

- Python 3.12 (testado com 3.12.10 no Windows 11).
- Bibliotecas, nas versões em que o repositório foi testado em 23/nov/2026:

| Pacote | Versão | Para quê |
|---|---|---|
| numpy | 2.4.6 | embeddings LSA e similaridade |
| chromadb | 1.1.1 | banco vetorial do cap. 4 (opcional no resto) |
| fastapi | 0.136.1 | API do cap. 12 |
| httpx | 0.28.1 | `TestClient` da FastAPI nos testes |
| pydantic | 2.12.5 | validação da entrada da API |
| pytest | 9.0.3 | testes |
| uvicorn | 0.47.0 | só para subir a API de verdade (opcional) |

Nesta máquina tudo já estava instalado; nada foi instalado para o livro. As versões exatas estão em `requirements.txt`. Em outra máquina:

```
python -m venv .venv
.venv\Scripts\activate          (Linux e macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Como rodar

Na raiz do repositório:

```
python -m pytest -q tests        46 testes (45 passam; 1, o do modelo real, fica pulado)
python tools/validar.py          testes + demos dos 12 capítulos + bancada; escreve VALIDACAO.md
python tools/bancada.py          só a bancada; grava resultados/bancada.json
python cap05/demo.py             o resultado medido de um capítulo (troque o número)
cd final && uvicorn servidor:app sobe a API (POST /perguntar, GET /saude)
```

No Windows, se o terminal mostrar acento quebrado, rode antes `set PYTHONIOENCODING=utf-8`.

**Não edite `corpus/` ou `gabarito/` com a suíte rodando.** A fixture lê o corpus uma vez por sessão. Um arquivo sem a linha de origem ou sem título derruba o carregamento com o nome dele (`ValueError: rascunho.md: ...`); um arquivo lido no meio de uma gravação é lido de novo uma vez. Um arquivo gravado pela metade, mas já com cabeçalho e título, não tem como ser reconhecido: os testes de número falham. Se outro programa grava no corpus, grave num arquivo temporário e troque o nome no fim.

## Estrutura

```
corpus/                 25 documentos (.md); páginas marcadas com <!-- pagina N -->
corpus/versoes/         a versão 2027 da tabela de taxas (cap. 11) e o aviso de remoção
gabarito/perguntas.json 30 perguntas com documento e página esperados, mais 5 fora do escopo
cap01/ ... cap12/       só os arquivos novos de cada capítulo, mais um demo.py
final/rag/              o pacote completo (fonte da verdade)
final/servidor.py       a API pronta para o uvicorn
tests/                  o que o livro afirma, provado
tools/validar.py        roda tudo e escreve VALIDACAO.md
tools/bancada.py        as medições que viram números no livro
tools/bancada_minilm.py [BANCADA] opcional: o embedding padrão do Chroma (baixa 79,3 MB uma vez)
tools/sincronizar_caps.py copia de final/ para capNN/ (o teste confere se estão iguais)
resultados/             saída da bancada em JSON
notas/                  rodadas de medição guardadas durante a construção
experimentos/           medições à parte, fora do pipeline do livro (embedding multilíngue, cap. 4)
RESULTADOS.md           os números medidos e o que deu errado no caminho
requirements.txt        as versões exatas testadas
LICENSE                 MIT (proposta; ver "Licença")
```

Os arquivos dentro de `capNN/` são cópias dos módulos de `final/rag/` que nascem naquele capítulo, para leitura. Eles usam importação relativa; rode pelo `demo.py` do capítulo ou pelo `final/`.

## Módulos e capítulos

| Cap. | Arquivo | O que faz |
|---|---|---|
| 1 | `corpus.py` | lê os documentos com página, origem e versão |
| 2 | `chunking.py` | corte por tamanho, por frase, por seção e por estrutura (tabela inteira) |
| 3 | `texto.py`, `bm25.py` | normalização, radical simplificado, BM25 |
| 4 | `embeddings.py`, `vetores.py` | LSA local, busca por cosseno com numpy e com Chroma |
| 5 | `hibrido.py` | fusão por posição (RRF) e reordenação por cobertura |
| 6 | `contexto.py` | duplicata, orçamento de tokens, prompt numerado |
| 7 | `llm.py`, `citacao.py`, `llm_real.py` | FakeLLM, conferência de citação e o adaptador para modelo real |
| 8 | `recusa.py` | "não sei" com dois sinais da busca |
| 9 | `avaliacao.py` | recall@k e MRR no gabarito |
| 10 | `defesas.py` | quarentena de trecho suspeito e validação da saída |
| 11 | `indice.py` | índice incremental por assinatura do documento |
| 12 | `sistema.py`, `api.py` | o sistema montado e a API com cache e log |

## Sobre os embeddings

`embeddings.py` não é um modelo neural. É LSA (análise semântica latente): TF-IDF de palavras e de pedaços de 4 letras, reduzido por SVD com `numpy.linalg.svd`. O código pede 64 dimensões (`LSA(64)`), mas o SVD entrega no máximo uma dimensão por trecho de treino, e `vh[:64]` pega só as que existem. Na bancada (63 trechos) o embedding tem **63 dimensões**; no sistema final, com os 3 trechos do mural em quarentena (60 trechos), tem **60**. Confira com `modelo.base.shape`. Com todas as dimensões que o corpus permite, o SVD não descarta nada, e a ordem dos trechos fica idêntica à do TF-IDF de termos e pedaços (conferido nas 30 perguntas; ver `RESULTADOS.md`, seção 12): na prática, é uma busca por grafia, mais fina que a do BM25. Não sabe sinônimo que o corpus não mostra. Foi escolhido porque roda em qualquer máquina, sem download, e dá o mesmo resultado sempre.

O embedding padrão do Chroma (`all-MiniLM-L6-v2`) foi medido à parte em `tools/bancada_minilm.py`: precisa baixar 79,3 MB na primeira vez e, sendo um modelo marcado como de inglês na página oficial (`language: en`, https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), ficou abaixo do LSA neste corpus em português (ver `RESULTADOS.md`). Um modelo multilíngue foi medido à parte: ver a seção seguinte.

## Experimento: embedding multilíngue

O capítulo 4 ("Busca por pedaço de palavra, e o que é sentido de verdade") compara o LSA do livro com um modelo de sentido de verdade, o `intfloat/multilingual-e5-small` (licença MIT, vetores de 384 dimensões, ONNX fp32 de 448,5 MiB). O experimento fica em `experimentos/embedding_multilingue/` e **não altera nada** de `final/`, `capNN/`, `tests/` ou do gabarito: o pipeline do livro continua com o LSA.

O que ele mede, no mesmo corpus (63 trechos) e com a mesma fusão RRF:
- o gabarito de 30 perguntas, com BM25, LSA, e5 e os híbridos;
- 8 perguntas de paráfrase (`parafrases.json`), escritas sem as palavras do documento certo;
- notas das perguntas fora do escopo e tempos (carga, indexação, consulta).

Também mede o `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0), que trunca todos os trechos no teto de 128 tokens; a comparação com ele é desfavorável por construção.

**Requisitos.** `onnxruntime` e `tokenizers` (já vêm com o `chromadb`) e `numpy`. Sem torch, sem sentence-transformers. Para baixar os modelos, `huggingface_hub` e internet uma vez.

**Como rodar**, na raiz do repositório:

```
pip install huggingface_hub                              (só se ainda não tiver)
python experimentos/embedding_multilingue/baixar_modelos.py   baixa os dois modelos, cerca de 470 MB cada, para experimentos/embedding_multilingue/modelos/
python experimentos/embedding_multilingue/rodar.py            imprime e grava resultado.json
```

A pasta `modelos/` está no `.gitignore`. Para baixar só o e5, edite a lista `REPOS` em `baixar_modelos.py` e a lista `MODELOS` em `rodar.py`. A variante quantizada do e5 (`onnx/model_qint8_avx512_vnni.onnx`, 118.346.824 bytes, cerca de 118 MB, segundo a lista de arquivos do repositório do modelo: https://huggingface.co/intfloat/multilingual-e5-small/tree/main/onnx) não foi medida.

**Resultado (23/nov/2026; detalhes e limites em `experimentos/embedding_multilingue/RESULTADO.md`):**

| Modo | Paráfrases no top 5 (de 8) | Recall@5 (30) | MRR@10 (30) |
|---|---|---|---|
| BM25 | 1 | 0,933 | 0,905 |
| Vetor LSA (livro) | 2 | 0,967 | 0,884 |
| Híbrido BM25 + LSA (livro) | 1 | 0,967 | 0,908 |
| Vetor e5-small | 7 | 0,967 | 0,835 |
| Híbrido BM25 + e5-small | 3 | 0,967 | 0,886 |

O e5 acha o que a busca por pedaço de palavra não acha (paráfrases; a P01 em 2º), mas não ganha no gabarito, que é quase todo lexical. A RRF simples esconde os acertos dele (7 para 3). As 8 paráfrases foram escritas por quem conhecia o corpus: a direção é clara, o tamanho do efeito não. Uma consulta leva de 4 a 6 ms, contra cerca de 0,1 ms do LSA (duas execuções, CPU). Os números de qualidade se repetem a cada execução; os tempos variam, e `resultado.json` guarda os da execução registrada.

## Sobre o FakeLLM

Ele recebe o prompt como texto, como um LLM de verdade, e devolve JSON. Por dentro é extrativo: escolhe a linha dos documentos que mais cobre a pergunta e a cita. Não entende sinônimo, e o placar de respostas reflete isso (22 de 30). Com `credulo=True`, imita o pior caso do capítulo 10: obedece a qualquer ordem escrita nos documentos.

## Modelo real

`final/rag/llm_real.py` traz `ModeloAnthropic`, uma classe com o mesmo método do `FakeLLM` (`completar(prompt) -> str`) que chama a API de mensagens da Anthropic por `httpx`. **Não foi medido com modelo real no livro**: nenhum número do livro vem dele.

- Chave: variável de ambiente `ANTHROPIC_API_KEY`. Nenhuma chave fica em arquivo do repositório.
- Modelo: variável `ANTHROPIC_MODEL`; sem ela, `claude-opus-5-5`.
- Endpoint `https://api.anthropic.com/v1/messages`, cabeçalhos `x-api-key` e `anthropic-version: 2026-10-21`, resposta com blocos `content` de tipo `text`: conferidos em 23/nov/2026 em https://platform.claude.com/docs/en/get-started , https://platform.claude.com/docs/en/api/versioning e https://platform.claude.com/docs/en/about-claude/models/overview .
- Uso: `Sistema(docs, llm=ModeloAnthropic())`. Cada pergunta respondida vira uma chamada paga.

`tests/test_cap07_modelo_real.py` confere o pedido e a leitura da resposta com `httpx.MockTransport`, sem rede. O último teste chama a API de verdade e só roda com `ANTHROPIC_API_KEY` definida **e** `RAG_TESTE_REAL=1`, para que a suíte nunca gaste dinheiro sem você pedir.

## Licença

Proposta: código, corpus inventado e gabarito sob a licença MIT (arquivo `LICENSE`, em nome de YellowKode Academy, 2026). **A decisão final é do dono do repositório antes de publicar.** Os modelos baixados pelo experimento do capítulo 4 não fazem parte do repositório e seguem a licença de cada um (MIT no e5, Apache-2.0 no paraphrase-MiniLM).
