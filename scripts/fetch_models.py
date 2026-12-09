"""Download the two open models Gridwise uses, from their original Hugging Face repositories, and verify them.

    python scripts/fetch_models.py            # -> models/
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = {
    # Qwen3-0.6B (Apache-2.0), 4-bit GGUF quantisation for llama.cpp
    "Qwen3-0.6B-Q4_K_M.gguf": ("https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf",
                               "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"),
    # all-MiniLM-L6-v2 sentence embeddings (Apache-2.0), ONNX export + tokenizer
    "minilm.onnx": ("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/c9745ed1d9f207416be6d2e6f8de32d1f16199bf/onnx/model.onnx",
                    "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    "minilm-tokenizer.json": ("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/c9745ed1d9f207416be6d2e6f8de32d1f16199bf/tokenizer.json",
                              "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(dest: str = "models") -> int:
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in MODELS.items():
        path = out / name
        if not path.exists():
            print(f"downloading {name}", flush=True)
            urllib.request.urlretrieve(url, path)
        if digest and sha256(path) != digest:
            print(f"{name}: checksum mismatch", file=sys.stderr)
            path.unlink()
            return 1
        print(f"ok {name} ({path.stat().st_size // 1_000_000} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
