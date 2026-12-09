import json

from fastapi.testclient import TestClient

from gridwise.app import create_app
from gridwise.ops import OpsDB
from gridwise.rag import Assistant
from tests.conftest import FakeLLM


def events(resp):
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_ask_streams_retrieval_tokens_and_verdict(index, tmp_path):
    llm = FakeLLM(["Class 3 gloves are required for 25 kV systems [1]."])
    c = TestClient(create_app(Assistant(index, llm), OpsDB(tmp_path / "o.db")))
    evs = events(c.post("/api/ask", json={"question": "Which gloves for 25 kV?"}))
    kinds = [e["type"] for e in evs]
    assert kinds[0] == "retrieval" and kinds[-1] == "done" and kinds.count("token") > 3
    assert evs[-1]["grounding"]["score"] == 1.0
    assert c.get("/api/health").json()["documents"] == 12
    assert len(c.get("/api/docs").json()) == 12
    assert "0.9 m" in c.get("/api/docs/switching-and-tagging").json()["markdown"]
    assert c.get("/api/docs/..%2Fetc").status_code == 404
