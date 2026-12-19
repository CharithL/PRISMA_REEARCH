"""Download and verify the three local study models without executing remote code."""

import hashlib
from pathlib import Path

import requests

FILES = {
    "screen": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "ecc1a19eece6494e2963cf74f78ace35916e8d0b803168ddd41db00979f18e39",
        "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    ),
    "embed": (
        "Xenova/all-MiniLM-L6-v2",
        "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
        "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    ),
    "rank": (
        "Xenova/ms-marco-MiniLM-L-6-v2",
        "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
}


def setup(root):
    for folder, (repo, model, tok) in FILES.items():
        directory = root / folder
        directory.mkdir(parents=True, exist_ok=True)
        for remote, expected in (
            ("onnx/model_quantized.onnx", model),
            ("tokenizer.json", tok),
        ):
            path = directory / Path(remote).name
            if (
                path.exists()
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected
            ):
                continue
            print("Downloading", repo, remote, flush=True)
            tmp = path.with_suffix(".partial")
            with (
                requests.get(
                    f"https://huggingface.co/{repo}/resolve/main/{remote}",
                    stream=True,
                    timeout=(15, 120),
                ) as r,
                tmp.open("wb") as out,
            ):
                r.raise_for_status()
                for block in r.iter_content(262144):
                    out.write(block)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
                raise ValueError("Unrecognized model file: " + str(path))
            tmp.replace(path)


if __name__ == "__main__":
    setup(Path(".cache/models"))
