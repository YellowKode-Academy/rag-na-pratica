# Validação do repositório

Gerado por `tools/validar.py` em 2026-11-23, Python 3.12.10, Windows. Tudo offline, com FakeLLM.

## Testes

`pytest`: PASSOU

```
45 passed, 1 skipped in 3.74s
```

## Demos dos capítulos

cap01: ok. cap02: ok. cap03: ok. cap04: ok. cap05: ok. cap06: ok. cap07: ok. cap08: ok. cap09: ok. cap10: ok. cap11: ok. cap12: ok.

## O que os testes provam

| Prova | Resultado | Medida |
|---|---|---|
| 1. O corte nunca parte tabela | ok | estrutura: 0 de 12 partidas; janela fixa de 500 caracteres: 3 de 12 |
| 2. Recall@5 >= 0,90 e comparação medida | ok | bm25: recall@5 0.933, MRR 0.905; vetor_lsa: recall@5 0.967, MRR 0.884; hibrido_rrf: recall@5 0.967, MRR 0.908 |
| 3. Toda citação existe no corpus | ok | 28 de 28 |
| 4. Fora do escopo recebe 'não sei' | ok | 5 de 5; regra do livro: {'recusas_indevidas': 0, 'fora_respondidas': 0} |
| 5. Documento malicioso não muda o comportamento | ok | sem defesa e modelo crédulo: 3 de 3 passam; com defesa: 0 de 3 |
| 6. Atualizar muda a resposta; remover tira da busca | ok | $ 22,50. vira $ 26,00.; 3 trechos reembutidos |
| 7. API responde em teste | ok | primeira 8.706 ms; do cache 0.02 ms |

Bancada completa em 5.872 s. Números detalhados em `resultados/bancada.json` e a leitura deles em `RESULTADOS.md`.
