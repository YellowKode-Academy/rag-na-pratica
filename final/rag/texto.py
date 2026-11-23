"""Cap. 3: normalizar e quebrar o texto em termos (base da busca por palavra)."""
import re
import unicodedata


def normalizar(texto: str) -> str:
    """Minúsculas e sem acento: 'Mensalidade' e 'mensalidade' viram o mesmo termo."""
    decomposto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in decomposto if not unicodedata.combining(c))


_PARADAS = """a o as os de da do das dos e em no na nos nas num numa um uma uns umas por pela pelo
para pra com sem que se ao aos à às é ou como qual quais quanto quanta quantos quantas quando onde
quem eu meu minha meus minhas posso pode vocês você voce ser são foi há tem ter isso isto esse essa
este esta me te lhe nos mais muito já não sim the"""
PARADAS = {normalizar(p) for p in _PARADAS.split()}


def radical(palavra: str) -> str:
    """Radical simplificado: tira plural e vogal final. Não é o RSLP; é o mínimo que ajuda.
    (Tirar também particípio e infinitivo foi testado e piorou o MRR: ver RESULTADOS.md.)"""
    for fim, troca in (("oes", "ao"), ("aes", "ao"), ("ais", "al"), ("eis", "el"), ("ns", "m")):
        if palavra.endswith(fim) and len(palavra) > 4:
            palavra = palavra[: -len(fim)] + troca
            break
    else:
        if palavra.endswith("s") and len(palavra) > 3:
            palavra = palavra[:-1]
    if len(palavra) > 4 and palavra[-1] in "aeo":
        palavra = palavra[:-1]
    return palavra


def termos(texto: str, usar_radical: bool = True) -> list[str]:
    palavras = re.findall(r"\w+", normalizar(texto))
    return [radical(p) if usar_radical else p for p in palavras if p not in PARADAS]
