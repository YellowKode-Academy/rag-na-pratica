"""Baixa os dois modelos ONNX (cerca de 470 MB cada) para modelos/. Precisa de huggingface_hub e internet uma vez."""
from pathlib import Path

from huggingface_hub import hf_hub_download

DESTINO = Path(__file__).resolve().parent / "modelos"
REPOS = ["intfloat/multilingual-e5-small", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]
for repo in REPOS:
    for arquivo in ("onnx/model.onnx", "tokenizer.json", "sentence_bert_config.json"):
        print(hf_hub_download(repo, arquivo, local_dir=str(DESTINO / repo.split("/")[1])))
