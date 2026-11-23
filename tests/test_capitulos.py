"""Regras do repositório: capítulos iguais ao final/, blocos de até 25 linhas, sem travessão."""
import ast
import sys
from pathlib import Path

from conftest import RAIZ

sys.path.insert(0, str(RAIZ / "tools"))
from sincronizar_caps import MAPA  # noqa: E402


def test_arquivos_dos_capitulos_iguais_ao_final():
    for cap, arquivos in MAPA.items():
        for nome in arquivos:
            copia = (RAIZ / cap / nome).read_bytes()
            assert copia == (RAIZ / "final" / "rag" / nome).read_bytes(), f"{cap}/{nome} desatualizado"


def test_todo_capitulo_tem_demo():
    assert all((RAIZ / cap / "demo.py").exists() for cap in MAPA)


def test_toda_funcao_cabe_em_25_linhas():
    """Concept-First: o livro mostra no máximo 25 linhas por bloco. Classe aparece método a método."""
    longas = []
    for arquivo in sorted((RAIZ / "final" / "rag").glob("*.py")):
        for no in ast.walk(ast.parse(arquivo.read_text(encoding="utf-8"))):
            if isinstance(no, ast.FunctionDef) and no.end_lineno - no.lineno + 1 > 25:
                longas.append(f"{arquivo.name}:{no.name}")
    assert longas == []


def test_sem_travessao_no_repositorio():
    proibidos = (chr(0x2014), chr(0x2013))  # travessão e meia-risca
    fora = {".git", "resultados", "modelos"}  # modelos/: arquivos baixados de terceiros (gitignore), não são do livro
    for arquivo in RAIZ.rglob("*"):
        if arquivo.suffix in {".py", ".md", ".json"} and not fora & set(arquivo.parts):
            texto = arquivo.read_text(encoding="utf-8")
            assert not any(p in texto for p in proibidos), arquivo.name
