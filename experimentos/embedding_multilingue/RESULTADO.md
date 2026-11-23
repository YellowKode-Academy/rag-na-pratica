# Experimento: embedding multilíngue no corpus do livro (23/nov/2026)

Nada de `final/`, `cap01` a `cap12`, `tests/` ou do gabarito foi tocado. Mesmo corpus (25 documentos, 63 trechos, corte por estrutura de 500), mesmo gabarito (30 perguntas + 5 fora do escopo), mesma fusão RRF (k = 60, profundidade 20). Reproduz com `python experimentos/embedding_multilingue/rodar.py` (modelos baixados antes por `baixar_modelos.py`). Números em `resultado.json`. Os do BM25, LSA e híbrido com LSA foram rodados, não copiados, e batem com `RESULTADOS.md`.

## Modelos

| | multilingual-e5-small | paraphrase-multilingual-MiniLM-L12-v2 |
|---|---|---|
| Licença (página oficial no Hugging Face) | MIT | Apache-2.0 |
| ONNX fp32 | 448,5 MiB (470 MB) | 448,5 MiB (470 MB) |
| Dimensão do vetor | 384 | 384 |
| Prefixo | `query: ` na pergunta, `passage: ` no trecho (a página manda usar mesmo em português) | nenhum |
| Teto de tokens | 512 | 128 |

As duas licenças permitem uso comercial. Total baixado: cerca de 0,9 GB, mas cada modelo fica abaixo de 600 MB.

**Instalação: nada foi instalado.** O `onnxruntime` 1.22 e o `tokenizers` 0.23 já vieram com o chromadb; o `huggingface_hub` já estava na máquina (só para baixar). O script faz tokenização, ONNX, média das posições (mean pooling) e normalização na mão: cerca de 40 linhas, sem torch, sem sentence-transformers, sem fastembed. Não foi preciso criar `.venv-exp` (ficou no `.gitignore` por precaução).

**Ressalva do MiniLM de paráfrase:** o teto é de 128 tokens e os 63 trechos passam disso (todos truncados). A comparação com ele é desfavorável por construção; o e5 não trunca nenhum.

## Placar nas 30 perguntas

| Método | Recall@1 | Recall@5 | MRR@10 | Fora do top 5 |
|---|---|---|---|---|
| BM25 | 0,867 | 0,933 | 0,905 | P01, P03 |
| Vetor LSA (livro) | 0,833 | 0,967 | 0,884 | P01 |
| Híbrido BM25 + LSA (livro) | 0,867 | 0,967 | **0,908** | P01 |
| Vetor e5-small | 0,733 | 0,967 | 0,835 | P15 |
| Híbrido BM25 + e5-small | 0,833 | 0,967 | 0,886 | P01 |
| Vetor paraphrase-MiniLM | 0,567 | 0,867 | 0,687 | P03, P05, P15, P28 |
| Híbrido BM25 + paraphrase-MiniLM | 0,733 | 0,900 | 0,803 | P01, P05, P15 |

No gabarito de 30 perguntas, que é quase todo lexical, o e5 **não ganha**: empata o recall@5 com o LSA e perde no recall@1 e no MRR. O híbrido com e5 fica abaixo do híbrido com LSA. Uma pergunta vale 3,3 pontos; a diferença de MRR (0,886 contra 0,908) é pequena.

O que o e5 acerta e os outros erram nas 30:
- **P01** ("durante a semana" contra "Segunda a sexta"): e5 em 2º. BM25, LSA e híbrido com LSA ficam fora do top 10. É a pergunta que o livro inteiro admite não achar. Mas no híbrido com e5 ela some de novo (o BM25 não a tem, e trechos com dois votos passam à frente), então o híbrido não aproveita.
- **P03** ("mensalidade"): e5 em 3º, como o LSA; BM25 em 7º.

Onde o e5 erra e o BM25 não: **P15** (8º; BM25 em 1º), P05 (4º; BM25 1º), P13 (3º; BM25 2º), P27 e P28 (2º).

## Teste de sentido: 8 paráfrases (`parafrases.json`)

Escritas sem as palavras do documento (armazém por mercadinho, máquina de furar parede por furadeira, ressarcido em cédulas por reembolso em dinheiro vivo, latinhas por latas de alumínio...). Posição da página certa; "-" = fora do top 10.

| | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | No top 5 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | - | - | - | - | 1 | - | - | - | **1 de 8** |
| LSA (livro) | - | 8 | 5 | - | 3 | - | - | - | **2 de 8** |
| Híbrido BM25 + LSA | - | - | - | - | 2 | - | - | - | **1 de 8** |
| **e5-small** | 4 | **1** | 2 | 4 | 2 | 6 | 2 | 3 | **7 de 8** (Q6 em 6º) |
| Híbrido BM25 + e5 | - | 4 | - | 4 | 1 | 6 | - | - | 3 de 8 |
| paraphrase-MiniLM | 1 | - | 2 | 1 | 3 | 9 | 4 | 9 | 5 de 8 |

Este é o teste que o capítulo promete e o LSA não cumpre: sem palavra em comum, o BM25 acha 1 de 8 (a Q5, por coincidência de palavras soltas), o LSA com 63 dimensões acha 2, e o e5 acha 7 de 8 no top 5 e 8 de 8 no top 10. O sentido existe no e5.

**Aviso de honestidade:** as 8 paráfrases foram escritas depois de eu ler o corpus e são poucas (uma pergunta = 12,5 pontos). A direção é inequívoca (7 contra 1 e 2); o tamanho exato do efeito, não.

**O híbrido atrapalha aqui.** Com paráfrase, o BM25 não tem nada a votar, e a RRF premia trechos que aparecem nas duas listas (por ruído lexical) à frente do trecho que só o e5 enxergou: o híbrido com e5 cai de 7 para 3. A fusão do livro assume dois porteiros bons; quando um deles está cego, empurra o outro para baixo. Nas perguntas diretas o híbrido ajuda; nas de paráfrase, prejudica. Isso é material de capítulo e pede uma fusão ponderada (não testada aqui).

## Fora do escopo (melhor nota de cada pergunta)

| Método | Dentro: mín. | Dentro: média | Fora: média | Fora: máx. | Folga (mín. dentro - máx. fora) | AUC |
|---|---|---|---|---|---|---|
| BM25 | 3,628 | 8,796 | 3,336 | 5,020 | -1,392 | 0,983 |
| LSA | 0,444 | 0,745 | 0,586 | 0,809 | -0,365 | 0,833 |
| e5-small | 0,840 | 0,879 | 0,811 | 0,832 | **+0,008** | **1,000** |
| paraphrase-MiniLM | 0,361 | 0,625 | 0,358 | 0,436 | -0,074 | 0,953 |

O e5 é o único em que **um único limiar de nota separa as 35 perguntas** (AUC 1,0), mas a folga é de 0,008 numa faixa comprimida (0,81 a 0,88): todo cosseno do e5 é alto. Um limiar de 0,836 funciona aqui e não generaliza com 5 perguntas fora do escopo; a regra de dois sinais do livro (cobertura e BM25) continua mais segura. Para o LSA o cosseno não serve (o livro já mostrou: 0,809 para a bicicleta).

## Custo

| | BM25 | LSA | e5-small | paraphrase-MiniLM |
|---|---|---|---|---|
| Carga do modelo | 0 | 0 | 1,2 s | 1,3 s |
| Indexar 63 trechos | 5 ms | 43 ms | 1,6 s | 1,2 s |
| Uma consulta (só vetor, mediana) | 0,09 ms | 0,12 ms | 6,0 ms | 4,9 ms |
| Híbrido, uma consulta | | 0,24 ms | 5,1 ms | 5,2 ms |
| Disco | 0 | 0 | 448,5 MiB | 448,5 MiB |
| Dependências novas | nenhuma | nenhuma | onnxruntime + tokenizers (já vêm com o chromadb) | idem |

Máquina: Windows 11, CPU, Python 3.12.10; um processo, os tempos variam. A consulta fica 50 vezes mais lenta que a do LSA e ainda são 6 ms. A indexação de 63 trechos leva 1,6 s; num corpus de milhares de trechos passa a pesar (não medido). Para o leitor, o custo real é o download de 450 MB e o primeiro uso lento.

## O que isso significa para o livro

1. **O capítulo 4 só entrega "busca por sentido" com o modelo neural.** O LSA do companion é busca por grafia (já provado na revisão); o e5-small, sem treino extra, acha 7 de 8 paráfrases em que o BM25 acha 1.
2. **O gabarito atual não mostra isso.** Ele é feito de perguntas quase lexicais; trocar o embedding do livro inteiro não melhora os números dos caps. 4 a 12 (recall@5 igual, MRR menor) e custa refazer tudo. O ganho aparece só num teste de paráfrase, que o livro ainda não tem.
3. **Híbrido com RRF simples não aproveita o e5 nas paráfrases.** Se o livro adotasse o e5, o cap. 5 teria de ser reescrito (fusão ponderada).

## Recomendação

**(B), com um reforço: manter o LSA no código do livro, reescrever a moldura do cap. 4 como "busca por pedaço de palavra" e acrescentar um quadro [BANCADA] com o e5-small como o passo seguinte, mostrando as 8 paráfrases (BM25 1, LSA 2, e5 7).**

Motivo: (A) mexe nos caps. 4 a 12 e em todos os números, e o gabarito atual não pagaria o custo (o e5 empata o recall@5 e perde no MRR). (B) preserva o que foi medido, torna o título honesto e dá ao leitor dev o que ele quer ver: a diferença real entre grafia e sentido, com um modelo que roda local, sem conta e sem chave (MIT, 450 MB, cerca de 40 linhas de ONNX).

**(C) como upgrade, se o editor-chefe quiser o livro "de sentido de verdade":** (A) mais um segundo gabarito de paráfrases (20 ou mais perguntas, escritas antes de ver o resultado) para que o ganho apareça no placar, e fusão ponderada no cap. 5. É projeto de dias, não de horas, e deve vir depois da decisão de moldura.

## Limites do experimento

- 8 paráfrases escritas por mim, depois de ler o corpus; poucas e não cegas.
- Uma máquina; tempo é a mediana de 5 rodadas de 30 consultas.
- Variante fp32 do ONNX; a quantizada do e5 (118 MB) não foi medida e reduziria o download a um quarto.
- O e5 foi usado sem ajuste fino; nada foi treinado.
