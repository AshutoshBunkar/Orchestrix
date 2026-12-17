"""Fetch only the pinned, verified encoder files during the Render build."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def download(directory):
    directory.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        target = directory / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        url = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}/{name}"
        temp = target.with_suffix(".part")
        with urlopen(url, timeout=120) as src, temp.open("wb") as out:
            copyfileobj(src, out)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Checksum mismatch for {name}")
        temp.replace(target)


if __name__ == "__main__":
    download(Path(__file__).resolve().parent / "minilm")
