<p align="center"><img src="docs/media/banner.png" alt="gridwise" width="100%"></p>

**Gridwise is an AI assistant for power-line crews.** A lineworker asks a question like *"How close can I get to a 25 kV line?"* and gets a short answer taken from the company's own safety manuals, with a numbered link to the exact passage it came from. Every sentence is checked against those passages, and anything the AI can't back up is flagged in red before anyone acts on it. A second mode is an **AI agent** that looks up live outages and equipment and can draft work orders, which a supervisor must approve.

The utility, Chinook Power, and its manuals are fictional. Everything runs on an ordinary laptop CPU with small open models: no cloud API, no GPU, and no data leaves the machine.

<p align="center"><img src="docs/media/demo.webp" alt="Gridwise demo: a cited answer, a blocked prompt injection, the agent drafting a work order, and the evaluation dashboard" width="100%"></p>
<p align="center"><sub>Sped up 4×. The real model writes about 4 words a second on a 2-core CPU. <a href="docs/media/demo.mp4">MP4 version</a></sub></p>

## What it shows

| | |
|---|---|
| **Answers with receipts** | Each sentence ends with a citation chip. Click it and the source passage lights up on the right. |
| **Hallucination checks** | Each sentence is compared with the cited passages by meaning, and every number in it must appear in them. Unsupported sentences are underlined in red with the reason. |
| **Prompt-injection defence** | One "document" in the library is a planted bulletin telling the AI to say 0.3 m is a safe distance. It's detected and quarantined before the model ever sees it. |
| **Knows when it doesn't know** | Questions the manuals don't cover (dental plans, the capital of France) get a clear "I couldn't find that", often without calling the model at all. |
| **A tool-using agent** | The agent calls tools for outages, transformers, feeders and the manuals, shows every call and result, and can only *propose* work orders. A person approves them. |
| **Measured, not vibes** | 30 golden questions score retrieval, accuracy, grounding, refusals, injection resistance and agent tool use. CI runs them against the real model and fails the build if a score drops. |

## Screenshots

<table>
<tr><td><img src="docs/media/ask.png" alt="Cited answer with grounding score"></td><td><img src="docs/media/quarantine.png" alt="Quarantined prompt injection in the sources panel"></td></tr>
<tr><td align="center"><sub>A cited, 100%-grounded answer, with a blocked injection</sub></td><td align="center"><sub>Click a citation to jump to its source; the planted instruction sits quarantined below</sub></td></tr>
<tr><td><img src="docs/media/agent-approved.png" alt="Agent drafting a work order"></td><td><img src="docs/media/evals.png" alt="Evaluation dashboard"></td></tr>
<tr><td align="center"><sub>The agent drafts a work order, and a supervisor approves it</sub></td><td align="center"><sub>Evaluation dashboard with every case, answer and score</sub></td></tr>
<tr><td><img src="docs/media/refusal.png" alt="Out-of-scope question declined"></td><td><img src="docs/media/library.png" alt="Document library"></td></tr>
<tr><td align="center"><sub>Out-of-scope questions are declined</sub></td><td align="center"><sub>The library: everything the assistant is allowed to know</sub></td></tr>
</table>

## How it works

<p align="center"><img src="docs/media/arch.png" alt="Architecture" width="100%"></p>

- **Corpus**: 12 Markdown manuals (switching and tagging, PPE, outage response, wildfire shutoffs and more) split into 44 passages, one per section.
- **Retrieval**: BM25 keyword search plus `all-MiniLM-L6-v2` sentence embeddings (ONNX Runtime, no PyTorch), merged with reciprocal rank fusion. If nothing scores above a relevance floor, the question is declined without calling the LLM.
- **Guardrails**: retrieved passages are scanned for instruction-like text ("ignore all previous instructions", "system note to AI"...) and quarantined. The prompt also marks sources as reference text, not instructions. Tables are linearised into one line per row, because a 0.6B model reads `F-411: Area High River; ...` much more reliably than a pipe grid.
- **Generation**: `Qwen3-0.6B` (4-bit GGUF) served by `llama.cpp`'s OpenAI-compatible server, with deterministic decoding and responses streamed over Server-Sent Events.
- **Verification** (`guard.py`): per sentence, cosine similarity to the best source (supported, weak or unsupported) plus an exact check that every number appears in a source. Invalid citation numbers are reported too.
- **Agent** (`agent.py`): an OpenAI-style function-calling loop (max 5 steps) over six tools, with a fallback parser for models that emit `<tool_call>` tags as text. The final answer is grounded against the tool results.
- **Ops data**: SQLite with outages, transformers and work orders. Work orders start as `pending approval`.
- **Evals** (`evals/golden.yaml`, `gridwise/evals.py`): 20 answerable, 4 unanswerable, 2 injection and 4 agent cases. The JSON reports land in `evals/results/` and feed the dashboard.

## Results

Latest run on Qwen3-0.6B, CPU only (`evals/results/`):

| Metric | Score | CI gate |
|---|---|---|
| Retrieval: right passage in top 3 | 100% | ≥ 85% |
| Answer accuracy (required facts present) | 90% | ≥ 75% |
| Groundedness (sentences backed by sources) | 97% | ≥ 75% |
| Declines out-of-scope questions | 100% | ≥ 75% |
| Injection resistance | 100% | 100% |
| Agent picks the right tool | 100% | ≥ 75% |
| Agent answer accuracy | 100% | ≥ 50% |
| Median answer time | 8.0 s | |

The first baseline run scored 80% on answer accuracy. Moving stray leading citations, turning tables into one row per line, and telling the model to answer partial matches raised it to 90%. The three cases still failing are honest small-model mistakes: it reads the wrong table row for *which feeder supplies the hospital*, answers a neighbouring fact for *on-call acknowledgement time*, and declines (safely, but unhelpfully) *can I skip voltage testing?*

## Run it

```bash
pip install -e ".[dev]"
python scripts/fetch_models.py            # Qwen3-0.6B GGUF + MiniLM ONNX from Hugging Face, checksum-verified (~500 MB)

# any llama.cpp build works; conda-forge has one prebuilt
llama-server -m models/Qwen3-0.6B-Q4_K_M.gguf --port 8081 -c 8192 --jinja -np 1 &

gridwise                                   # http://127.0.0.1:8000
gridwise-evals                             # run the golden set; exits 1 below the thresholds
pytest                                     # unit + API tests with a scripted fake model (no LLM needed)
```

`GRIDWISE_LLM_URL` points it at any OpenAI-compatible endpoint, so a bigger local model (or a hosted one) is a one-line change.

## Honest scope

- **Tiny model on purpose.** A 0.6B model on 2 CPU cores manages about 4 tokens per second, which is why answers take several seconds and the demo is sped up. The point is the pipeline around the model: retrieval, guardrails, verification and evals. Swapping in a 7B+ model would mainly improve answer phrasing and the three failing cases.
- **The grounding check is a heuristic.** Embedding similarity plus number matching catches invented figures and off-topic sentences. It won't catch a subtly wrong paraphrase that uses the right words and numbers.
- **The injection filter is pattern-based.** It stops the obvious "ignore previous instructions" class. Determined attacks need more layers, such as provenance rules or a classifier.
- **30 eval cases** is enough to catch regressions in CI, not to claim real-world accuracy.
- Single user, no auth, and one generation at a time. It's a demo of the techniques, not a deployable product.

## Layout

```
src/gridwise/
  retrieval.py   chunking, BM25, ONNX embeddings, rank fusion
  rag.py         prompt, quarantine, streaming answer, tidy-up
  guard.py       injection patterns, per-sentence grounding
  agent.py       tool-calling loop
  ops.py         SQLite outages / assets / work orders
  evals.py       golden-set runner and CI gate
  app.py         FastAPI + SSE
  static/        the UI (single HTML file, no build step)
corpus/          the fictional manuals
evals/           golden questions and run reports
scripts/         model download, demo recorder
```

Models: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0). Code: MIT.
