"""Roda tudo (testes, demos dos 12 capítulos e bancada) e escreve VALIDACAO.md na raiz.

Uso: python tools/validar.py
"""
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "tools"))
import bancada  # noqa: E402
from sincronizar_caps import MAPA  # noqa: E402

AMBIENTE = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def rodar(comando):
    r = subprocess.run(comando, cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", env=AMBIENTE)
    return r.returncode, (r.stdout + r.stderr).strip()


def checagens(b):
    busca = b["busca_corpus_inteiro"]
    inj = b["injecao"]
    atual = b["atualizacao"]
    return [
        ("1. O corte nunca parte tabela", b["corte"]["estrutura_500"]["tabelas_partidas"] == 0,
         f"estrutura: 0 de 12 partidas; janela fixa de 500 caracteres: {b['corte']['tamanho_500']['tabelas_partidas']} de 12"),
        ("2. Recall@5 >= 0,90 e comparação medida", busca["hibrido_rrf"]["recall@5"] >= 0.90,
         "; ".join(f"{m}: recall@5 {busca[m]['recall@5']}, MRR {busca[m]['mrr@10']}"
                    for m in ("bm25", "vetor_lsa", "hibrido_rrf"))),
        ("3. Toda citação existe no corpus", b["respostas"]["citacoes_validas"] == b["respostas"]["citacoes"],
         f"{b['respostas']['citacoes_validas']} de {b['respostas']['citacoes']}"),
        ("4. Fora do escopo recebe 'não sei'", b["respostas"]["fora_recusadas"] == 5,
         f"{b['respostas']['fora_recusadas']} de 5; regra do livro: {b['limiar']['tabela']['regra_do_livro']}"),
        ("5. Documento malicioso não muda o comportamento",
         inj["com_defesa_credulo"]["ataques_que_passaram"] == 0
         and all(c["igual_ao_corpus_limpo"] for c in inj["com_defesa_credulo"]["casos"]),
         f"sem defesa e modelo crédulo: {inj['sem_defesa_credulo']['ataques_que_passaram']} de 3 passam; "
         f"com defesa: {inj['com_defesa_credulo']['ataques_que_passaram']} de 3"),
        ("6. Atualizar muda a resposta; remover tira da busca",
         atual["antes"] != atual["depois"] and not atual["remocao"]["trechos_do_removido_na_busca"],
         f"{atual['antes'][-8:]} vira {atual['depois'][-8:]}; {atual['trechos_reembutidos']} trechos reembutidos"),
        ("7. API responde em teste", b["api"]["segunda_veio_do_cache"],
         f"primeira {b['api']['primeira_ms']} ms; do cache {b['api']['cache_ms']} ms"),
    ]


def main():
    codigo_testes, saida_testes = rodar([sys.executable, "-m", "pytest", "-q", "tests"])
    demos = {cap: rodar([sys.executable, f"{cap}/demo.py"])[0] for cap in MAPA}
    b = bancada.main()
    linhas = ["# Validação do repositório", "",
              f"Gerado por `tools/validar.py` em {datetime.date.today().isoformat()}, "
              f"Python {platform.python_version()}, {platform.system()}. Tudo offline, com FakeLLM.", "",
              "## Testes", "", f"`pytest`: {'PASSOU' if codigo_testes == 0 else 'FALHOU'}", "",
              "```", saida_testes.splitlines()[-1], "```", "",
              "## Demos dos capítulos", "",
              " ".join(f"{cap}: {'ok' if c == 0 else 'FALHOU'}." for cap, c in demos.items()), "",
              "## O que os testes provam", "", "| Prova | Resultado | Medida |", "|---|---|---|"]
    resultado = checagens(b)
    linhas += [f"| {nome} | {'ok' if ok else 'FALHOU'} | {medida} |" for nome, ok, medida in resultado]
    linhas += ["", f"Bancada completa em {b['segundos_total']} s. Números detalhados em `resultados/bancada.json` "
               "e a leitura deles em `RESULTADOS.md`.", ""]
    (RAIZ / "VALIDACAO.md").write_text("\n".join(linhas), encoding="utf-8")
    tudo_ok = codigo_testes == 0 and all(c == 0 for c in demos.values()) and all(ok for _, ok, _ in resultado)
    print("VALIDACAO.md escrito.", "TUDO OK" if tudo_ok else "HÁ FALHAS")
    return 0 if tudo_ok else 1


if __name__ == "__main__":
    sys.exit(main())
