"""CPU MiniLM retrieval and evidence graph construction without lexical fallback."""

import hashlib
import re
from pathlib import Path

from .corpus import digest


class Encoder:
    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = Path(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        model = path / "model_quantized.onnx"
        tok = path / "tokenizer.json"
        self.signature = digest(
            [hashlib.sha256(x.read_bytes()).hexdigest() for x in (tok, model)]
        )
        self.session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(tok))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    def __call__(self, texts):
        import numpy as np

        outputs = []
        for j in range(0, len(texts), 16):
            batch = self.tokenizer.encode_batch(texts[j : j + 16])
            ids = np.array([t.ids for t in batch], dtype=np.int64)
            mask = np.array([t.attention_mask for t in batch], dtype=np.int64)
            hidden = self.session.run(
                ["last_hidden_state"],
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0]
            vectors = (hidden * mask[:, :, None]).sum(axis=1)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(vectors).all():
                raise ValueError("Invalid embedding")
            outputs.extend(vectors)
        return np.array(outputs)


def candidates(text):
    return [
        (m.start(), m.group())
        for m in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", text, re.DOTALL)
        if m.group()
    ]


def passages_for(encoder, qvec, text):
    import numpy as np

    spans = candidates(text)
    vectors = encoder([s for _, s in spans])
    scores = vectors @ qvec
    indexes = np.argsort(-scores)[:3]
    return [
        {"offset": spans[i][0], "text": spans[i][1], "score": float(scores[i])}
        for i in indexes
    ], vectors.mean(axis=0)


def index(folder, encoder, question, papers):
    import numpy as np

    path = folder / "semantic.npz"
    key = digest([papers, question, encoder.signature])
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data["signature"].item() != key:
                raise ValueError("Incompatible semantic index")
            import json

            return json.loads(data["spans"].item()), data["vectors"]
    q = encoder([question])[0]
    spans = []
    vectors = []
    for i, p in enumerate(papers):
        ranked, vector = passages_for(encoder, q, p["abstract"])
        spans.append(ranked)
        vectors.append(vector)
        if i % 100 == 0:
            print("Embedded", i + 1, flush=True)
    vectors = np.array(vectors)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all():
        raise ValueError("Invalid semantic matrix")
    import json

    np.savez(path, signature=key, spans=json.dumps(spans), vectors=vectors)
    return spans, vectors


def neighbors(papers, vectors):
    import numpy as np

    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)
    edges = []
    for i, row in enumerate(similarities):
        j = int(row.argmax())
        if i != j:
            edges.append(
                {
                    "from": papers[i]["doi"],
                    "to": papers[j]["doi"],
                    "cosine": float(row[j]),
                }
            )
    return edges


if __name__ == "__main__":
    import json
    import sys

    from .corpus import QUESTION

    folder = Path(sys.argv[1])
    papers = json.loads((folder / "corpus.json").read_text())["papers"]
    index(folder, Encoder(sys.argv[2]), QUESTION, papers)


def relevance(folder, path, papers, question):
    """Cross-encode question and article text, retaining one scalar per source."""
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    path = Path(path)
    model = path / "model_quantized.onnx"
    tok = path / "tokenizer.json"
    signature = digest(
        [
            papers,
            question,
            hashlib.sha256(model.read_bytes()).hexdigest(),
            hashlib.sha256(tok.read_bytes()).hexdigest(),
        ]
    )
    cache = folder / "relevance.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if data["signature"].item() != signature:
                raise ValueError("Incompatible ranker cache")
            return data["scores"], signature
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(model), options, providers=["CPUExecutionProvider"]
    )
    tokenizer = Tokenizer.from_file(str(tok))
    tokenizer.enable_truncation(max_length=512, strategy="only_second", stride=32)
    scores = []
    for i, p in enumerate(papers):
        if i % 100 == 0:
            print("Cross-encoded", i, flush=True)
        seq = tokenizer.encode(question, p["title"] + " " + p["abstract"])
        values = []
        for t in [seq, *seq.overflowing]:
            data = {
                "input_ids": np.array([t.ids], np.int64),
                "attention_mask": np.array([t.attention_mask], np.int64),
                "token_type_ids": np.array([t.type_ids], np.int64),
            }
            values.append(session.run(["logits"], data)[0].item())
        scores.append(max(values))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite relevance score")
    np.savez(cache, scores=scores, signature=signature)
    return np.array(scores), signature
