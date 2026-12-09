import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("GRIDWISE_CORPUS", str(ROOT / "corpus"))
os.environ.setdefault("GRIDWISE_MODELS", str(ROOT / "models"))

from gridwise.llm import Reply, Usage


@pytest.fixture(scope="session")
def index(tmp_path_factory):
    if not (Path(os.environ["GRIDWISE_MODELS"]) / "minilm.onnx").exists():
        pytest.skip("embedding model not downloaded (python scripts/fetch_models.py)")
    from gridwise.retrieval import Index

    return Index(cache=tmp_path_factory.mktemp("cache") / "emb.npy")


class FakeLLM:
    """Scripted stand-in for the model: returns queued replies and records every prompt it was sent."""

    model = "fake"

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.seen: list[list[dict]] = []

    def _next(self):
        return self.replies.pop(0) if self.replies else Reply("I couldn't find that in the Chinook Power manuals.")

    def chat(self, messages, tools=None, **kw):
        self.seen.append(messages)
        r = self._next()
        return r if isinstance(r, Reply) else Reply(r)

    def stream(self, messages, **kw):
        self.seen.append(messages)
        r = self._next()
        text = r.content if isinstance(r, Reply) else r
        for word in text.split(" "):
            yield word + " "
        yield Usage(100, len(text.split()), 0.1, 40.0)

    def health(self):
        return {"ok": True, "model": "fake"}


@pytest.fixture
def fake_llm():
    return FakeLLM()
