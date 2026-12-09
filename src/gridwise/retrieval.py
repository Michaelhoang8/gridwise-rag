"""Corpus loading, heading-aware chunking, and hybrid retrieval (BM25 + MiniLM embeddings, fused with RRF)."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODELS = Path(os.environ.get("GRIDWISE_MODELS", "models"))
CORPUS = Path(os.environ.get("GRIDWISE_CORPUS", "corpus"))
STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with", "what", "which", "who", "how", "when", "do", "does", "i", "my", "we", "our", "you", "your", "can", "should", "must", "any", "all", "per"}


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if t not in STOP]


@dataclass
class Chunk:
    id: str
    doc: str
    doc_title: str
    section: str
    text: str
    code: str = ""
    toks: list[str] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        return {"id": self.id, "doc": self.doc, "doc_title": self.doc_title, "section": self.section, "text": self.text, "code": self.code}


class Embedder:
    """sentence-transformers/all-MiniLM-L6-v2 exported to ONNX, run with onnxruntime (mean pooling, L2 normalised)."""

    def __init__(self, model_dir: Path = MODELS):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(model_dir / "minilm-tokenizer.json"))
        self.tok.enable_truncation(256)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("GRIDWISE_EMBED_THREADS", "2"))
        self.sess = ort.InferenceSession(str(model_dir / "minilm.onnx"), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def __call__(self, texts: list[str], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i : i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]
            m = mask[..., None].astype(np.float32)
            vec = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out.append(vec / np.linalg.norm(vec, axis=1, keepdims=True))
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


def load_corpus(root: Path = CORPUS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(root.glob("*.md")):
        text = path.read_text()
        title_m = re.match(r"#\s+(.+)", text)
        title = title_m.group(1).strip() if title_m else path.stem
        code_m = re.search(r"\(([A-Z]{2,4}-[A-Z]{2,4}-\d{3})\)", title)
        parts = re.split(r"(?m)^##\s+", text)
        preamble = parts[0].split("\n", 1)[1].strip() if "\n" in parts[0] else ""
        for n, part in enumerate(parts[1:], 1):
            heading, _, body = part.partition("\n")
            body = body.strip()
            if not body:
                continue
            ctext = f"{title}\n{heading.strip()}\n{body}"
            c = Chunk(f"{path.stem}#{n}", path.stem, title, heading.strip(), ctext, code_m.group(1) if code_m else "")
            c.toks = tokens(ctext)
            chunks.append(c)
        if len(parts) == 1 or (preamble and len(parts) > 1 and n == 0):
            c = Chunk(f"{path.stem}#0", path.stem, title, "Overview", f"{title}\n{preamble}")
            c.toks = tokens(c.text)
            chunks.append(c)
    return chunks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avg = sum(map(len, docs)) / max(1, len(docs))
        self.df = Counter(t for d in docs for t in set(d))
        self.tf = [Counter(d) for d in docs]
        self.n = len(docs)

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for q in set(query):
            if q not in self.df:
                continue
            idf = math.log(1 + (self.n - self.df[q] + 0.5) / (self.df[q] + 0.5))
            for i, tf in enumerate(self.tf):
                f = tf.get(q, 0)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(self.docs[i]) / self.avg))
        return s


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score
    dense: float  # cosine similarity to the question
    bm25: float
    rank: int

    def to_dict(self) -> dict:
        return {**self.chunk.to_dict(), "score": round(self.score, 4), "dense": round(self.dense, 4), "bm25": round(self.bm25, 3),
                "rank": self.rank}


class Index:
    def __init__(self, corpus: Path = CORPUS, embedder: Embedder | None = None, cache: Path | None = None):
        self.chunks = load_corpus(corpus)
        self.embed = embedder or Embedder()
        self.bm25 = BM25([c.toks for c in self.chunks])
        digest = hashlib.sha256("".join(c.text for c in self.chunks).encode()).hexdigest()[:16]
        cache = cache or Path(os.environ.get("GRIDWISE_CACHE", ".cache")) / f"emb-{digest}.npy"
        if cache.exists():
            self.vectors = np.load(cache)
        else:
            self.vectors = self.embed([c.text for c in self.chunks])
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.vectors)

    def search(self, query: str, k: int = 4, rrf_k: int = 60) -> list[Hit]:
        qv = self.embed([query])[0]
        dense = self.vectors @ qv
        sparse = self.bm25.scores(tokens(query))
        dr = {int(i): r for r, i in enumerate(np.argsort(-dense))}
        sr = {int(i): r for r, i in enumerate(np.argsort(-sparse))}
        fused = {i: 1 / (rrf_k + dr[i] + 1) + (1 / (rrf_k + sr[i] + 1) if sparse[i] > 0 else 0) for i in range(len(self.chunks))}
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(self.chunks[i], fused[i], float(dense[i]), float(sparse[i]), r + 1) for r, i in enumerate(order)]

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == chunk_id), None)
