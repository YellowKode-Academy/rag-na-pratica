"""Cap. 1: carrega o corpus. Um arquivo .md por documento, páginas marcadas com <!-- pagina N -->."""
import re
import time
from dataclasses import dataclass
from pathlib import Path

MARCA_PAGINA = re.compile(r"<!-- pagina (\d+) -->")
CABECALHO = re.compile(r"<!-- origem: (\w+) \| versao: (\d+) \| atualizado: ([\d-]+) -->")


@dataclass
class Documento:
    id: str
    titulo: str
    paginas: dict[int, str]
    origem: str = "oficial"
    versao: int = 1


def ler_texto(caminho: Path) -> str:
    """Lê o arquivo inteiro. Sem cabeçalho ou título (gravação pela metade?), tenta mais uma vez."""
    for espera in (0.0, 0.2):
        time.sleep(espera)
        bruto = Path(caminho).read_text(encoding="utf-8")
        if CABECALHO.search(bruto) and re.search(r"^# .+$", bruto, re.M):
            return bruto
    raise ValueError(f"{Path(caminho).name}: falta a linha '<!-- origem: ... -->' ou o título '# '")


def ler_documento(caminho: Path) -> Documento:
    bruto = ler_texto(caminho)
    meta = CABECALHO.search(bruto)
    titulo = re.search(r"^# (.+)$", bruto, re.M).group(1).strip()
    partes = MARCA_PAGINA.split(bruto)  # [antes, "1", texto1, "2", texto2, ...]
    paginas = {int(n): t.strip() for n, t in zip(partes[1::2], partes[2::2])}
    doc_id = Path(caminho).name.split(".")[0]  # tabela-taxas.v2.md vira tabela-taxas
    return Documento(doc_id, titulo, paginas, meta.group(1), int(meta.group(2)))


def carregar_corpus(pasta) -> list[Documento]:
    """Lê só os .md da raiz da pasta; a subpasta versoes/ fica de fora."""
    return [ler_documento(p) for p in sorted(Path(pasta).glob("*.md"))]
