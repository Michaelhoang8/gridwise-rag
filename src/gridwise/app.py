"""Gridwise web app: streaming Q&A over the manuals, the ops agent, eval reports and the document library."""

from __future__ import annotations

import json
import logging
import os
import threading
from importlib import resources
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .agent import Agent
from .ops import OpsDB
from .rag import Assistant
from .retrieval import CORPUS, Index

log = logging.getLogger("gridwise")
RESULTS = Path(os.environ.get("GRIDWISE_RESULTS", "evals/results"))


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)


class Approval(BaseModel):
    approver: str = "supervisor"


def sse(events) -> StreamingResponse:
    def gen():
        try:
            for ev in events:
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        except Exception as e:
            log.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def create_app(assistant: Assistant | None = None, ops: OpsDB | None = None) -> FastAPI:
    assistant = assistant or Assistant(Index())
    ops = ops or OpsDB()
    agent = Agent(assistant, ops)
    llm_lock = threading.Lock()  # one generation at a time on a small CPU box
    app = FastAPI(title="Gridwise")

    def locked(gen):
        with llm_lock:
            yield from gen

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return resources.files("gridwise").joinpath("static/index.html").read_text()

    @app.get("/nice-try", response_class=HTMLResponse, include_in_schema=False)
    def nice_try():
        return resources.files("gridwise").joinpath("static/nice-try.html").read_text()

    @app.get("/fonts/{name}", include_in_schema=False)
    def font(name: Literal["Stencil.woff2", "Text400.woff2", "Text700.woff2"]):
        data = resources.files("gridwise").joinpath("static/fonts", name).read_bytes()
        return Response(data, media_type="font/woff2", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/health")
    def health():
        docs = sorted({c.doc for c in assistant.index.chunks})
        return {"llm": assistant.llm.health(), "chunks": len(assistant.index.chunks), "documents": len(docs),
                "embedding_model": "all-MiniLM-L6-v2 (ONNX)"}

    @app.post("/api/ask")
    def ask(q: Question):
        return sse(locked(assistant.events(q.question)))

    @app.post("/api/agent")
    def run_agent(q: Question):
        return sse(locked(agent.run(q.question)))

    @app.get("/api/docs")
    def docs():
        out = {}
        for c in assistant.index.chunks:
            d = out.setdefault(c.doc, {"doc": c.doc, "title": c.doc_title, "code": c.code, "sections": []})
            d["sections"].append({"id": c.id, "section": c.section})
        return list(out.values())

    @app.get("/api/docs/{doc}")
    def doc(doc: str):
        path = Path(CORPUS) / f"{Path(doc).name}.md"
        if not path.exists():
            raise HTTPException(404, "no such document")
        return {"doc": doc, "markdown": path.read_text(),
                "chunks": [c.to_dict() for c in assistant.index.chunks if c.doc == doc]}

    @app.get("/api/evals")
    def evals():
        out = []
        for p in sorted(RESULTS.glob("*.json")):
            r = json.loads(p.read_text())
            out.append({"run": r["run"], "model": r.get("model"), "summary": r["summary"], "gate": r.get("gate", {})})
        return out

    @app.get("/api/evals/{run}")
    def eval_run(run: str):
        p = RESULTS / f"{Path(run).name}.json"
        if not p.exists():
            raise HTTPException(404, "no such run")
        return json.loads(p.read_text())

    @app.get("/api/ops/outages")
    def outages():
        return ops.list_outages()

    @app.get("/api/workorders")
    def workorders():
        return ops.work_orders()

    @app.post("/api/workorders/{wo}/approve")
    def approve(wo: str, body: Approval):
        r = ops.approve(wo, body.approver)
        if not r["approved"]:
            raise HTTPException(409, "not pending")
        return r

    @app.post("/api/ops/reset")
    def reset():
        ops.reset()
        return {"ok": True}

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")), log_level="warning")


if __name__ == "__main__":
    main()
