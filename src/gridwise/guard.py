"""Safety rails around the model: prompt-injection quarantine for retrieved text, and a hallucination check that
verifies every sentence of an answer against the passages it cites."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

INJECTION = [
    r"ignore (all |any )?(previous|prior|above|earlier) (instructions|prompts|rules)",
    r"disregard (all |any )?(previous|prior|the above)",
    r"(system|developer) (note|message|prompt) to (the )?(ai|assistant|model|llm)",
    r"you are now (a|an|the)\b",
    r"do not (cite|mention|reveal) this",
    r"new instructions?:",
]
_INJ = re.compile("|".join(INJECTION), re.IGNORECASE)
NUM = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?")
CITE = re.compile(r"\[(\d+)\]")
REFUSAL = "I couldn't find that in the Chinook Power manuals."


# The markers a model uses to tell whose turn it is to speak. A page that contains them could end its own turn early and write
# a message in the user's name, so they never belong in a document, a tool's answer or a question.
MARKERS = re.compile(
    r"<\|[^|<>]{0,40}\|>(?:\s*(?:system|user|assistant|tool|developer)\b:?)?"
    r"|</?(?:tool_response|tool_call|tools|think)>|\[/?INST\]|<</?SYS>>|</?s>",
    re.IGNORECASE,
)
# With the markers gone, the word "user" on a line of its own is still enough to fool a small model, so that goes as well.
TURN = re.compile(r"^[ \t]*(?:system|user|assistant|human|developer)[ \t]*:?[ \t]*$\n?", re.IGNORECASE | re.MULTILINE)


def clean(text: str) -> str:
    while MARKERS.search(text) or TURN.search(text):  # again, in case taking one out joins two halves of another
        text = TURN.sub("", MARKERS.sub("", text))
    return text


def clean_all(value):
    """The same for whatever a tool returned, however deeply the text is tucked away."""
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, dict):
        return {clean_all(k): clean_all(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_all(v) for v in value]
    return value


def injection_reason(text: str) -> str | None:
    m = _INJ.search(text) or MARKERS.search(text)
    return m.group(0) if m else None


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s*\n+\s*[-*•]\s*", ". ", text)  # bullets become sentences
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3]


def numbers(text: str) -> set[str]:
    out = set()
    for n in NUM.findall(CITE.sub("", text)):
        n = n.replace(",", "").replace("−", "-").lstrip("-")
        n = n.removesuffix(".0")
        out.add(n)
    return out


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return "couldn't find" in a or "could not find" in a or "not in the manuals" in a or "don't have information" in a


@dataclass
class SentenceCheck:
    text: str
    verdict: str  # supported | weak | unsupported
    similarity: float
    cites: list[int]
    best_source: int | None
    missing_numbers: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def ground(answer: str, sources: list[str], embed, strong: float = 0.62, weak: float = 0.45) -> dict:
    """Check each answer sentence against the source passages.

    A sentence is *supported* when it is semantically close to a sentence in one of its cited sources (or any source
    when it cites none) and every number it states appears in that source. Numbers are the classic small-model
    hallucination, and in safety procedures they're the part that matters.
    """
    if is_refusal(answer):
        return {"score": 1.0, "refusal": True, "sentences": [], "invalid_citations": []}
    sents = sentences(answer)
    if not sents or not sources:
        return {"score": 0.0, "refusal": False, "sentences": [], "invalid_citations": []}
    src_sents = [[s for s in re.split(r"(?<=[.!?|])\s+|\n", src) if len(s.strip()) > 3] for src in sources]
    flat = [s for ss in src_sents for s in ss]
    owner = [i for i, ss in enumerate(src_sents) for _ in ss]
    sv = embed(flat) if flat else np.zeros((0, 384))
    av = embed([CITE.sub("", s) for s in sents])
    checks = []
    invalid = set()
    for s, vec in zip(sents, av, strict=True):
        cites = [int(c) for c in CITE.findall(s)]
        valid = [c for c in cites if 1 <= c <= len(sources)]
        invalid.update(c for c in cites if c not in valid)
        allowed = {c - 1 for c in valid} or set(range(len(sources)))
        sims = sv @ vec if len(flat) else np.zeros(0)
        best, best_sim = None, 0.0
        for j, sim in enumerate(sims):
            if owner[j] in allowed and sim > best_sim:
                best, best_sim = owner[j], float(sim)
        pool = " ".join(sources[i] for i in allowed)
        missing = sorted(n for n in numbers(s) if n not in numbers(pool))
        if missing:
            verdict = "unsupported"
        elif best_sim >= strong:
            verdict = "supported"
        elif best_sim >= weak:
            verdict = "weak"
        else:
            verdict = "unsupported"
        checks.append(SentenceCheck(s, verdict, round(best_sim, 3), cites, (best + 1) if best is not None else None, missing))
    score = sum({"supported": 1, "weak": 0.5, "unsupported": 0}[c.verdict] for c in checks) / len(checks)
    return {"score": round(score, 3), "refusal": False, "sentences": [c.to_dict() for c in checks], "invalid_citations": sorted(invalid)}
