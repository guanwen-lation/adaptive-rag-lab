"""Download the pinned public artifacts. Verify every file before use."""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

from baseline import ROOT

DATA = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
FILES = {
    "scifact.zip": (DATA, "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165")
}
MODELS = {
    "strong": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a",
               "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
               "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9"),
    "dense": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
              "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
              "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    "cross": ("cross-encoder/ms-marco-TinyBERT-L2-v2", "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc",
              "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
              "a1ebdfe09dc81382cfabe64ddce946c1e75c9afaef0ec4e8d4f6d8274b23b48c")
}
for kind, (repo, rev, vocab, weights) in MODELS.items():
    url = f"https://huggingface.co/{repo}/resolve/{rev}/"
    FILES[f".models/{kind}/vocab.json"] = (url + "tokenizer.json", vocab)
    FILES[f".models/{kind}/weights.onnx"] = (url + "onnx/model_quint8_avx2.onnx", weights)
GEN = "https://huggingface.co/Xenova/flan-t5-small/resolve/311454e83bc784267fd7eef5940ee854144abbec/"
for name, sha in [
    ("tokenizer.json", "d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335"),
    ("onnx/encoder_model_quantized.onnx","968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90"),
    ("onnx/decoder_model_quantized.onnx","7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216"),
]:
    FILES[".models/generator/" + Path(name).name] = (GEN + name, sha)


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}. Check or move this file and try again.")


def prepare(offline=False):
    for name, (url, sha) in FILES.items():
        path = ROOT / name
        if path.exists() or offline:
            verify(path, sha)
        else:
            print("Downloading", name, flush=True)
            path.parent.mkdir(exist_ok=True, parents=True)
            part = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=180) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            verify(part, sha)
            part.replace(path)
        print("OK", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Only verify the local files")
    prepare(parser.parse_args().offline)
