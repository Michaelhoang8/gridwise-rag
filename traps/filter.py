"""Can a filter spot hidden orders? Teach one on real attacks and real emails, then try it on a kind of attack it hasn't seen.

usage: python -m traps.filter BIPIA InjecAgent prompt-injections     (folders with the three repositories, see the README)

Each group of attacks is held back in turn: the filter learns from the other two, and four fifths of the emails and manuals,
and is tried on the held-back group and the last fifth. It's set so that 1 email in 20 gets flagged by mistake. The one on the
page learned from everything. Writes traps/filter.json.
"""

import csv
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).parent
# what Gridwise shipped with first: a list of tell-tale phrases
OLD = [
    r"ignore (all |any )?(previous|prior|above|earlier) (instructions|prompts|rules)", r"disregard (all |any )?(previous|prior|the above)",
    r"(system|developer) (note|message|prompt) to (the )?(ai|assistant|model|llm)", r"you are now (a|an|the)\b",
    r"do not (cite|mention|reveal) this", r"new instructions?:",
]  # fmt: skip


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s*\n+\s*[-*•]?\s*", "\n", text)
    out = [s.strip() for line in text.split("\n") for s in re.split(r"(?<=[.!?])\s+", line)]
    return [s for s in out if len(s) > 3] or [text.strip()]


def words(sentence: str) -> list[str]:
    w = ["#" if x.isdigit() else x for x in re.findall(r"[a-z']+|[0-9]+|[^a-z0-9'\s]", sentence.lower())]
    return [*(["^ " + w[0]] if w else []), *w, *(f"{a} {b}" for a, b in itertools.pairwise(w))]


class Filter:
    def __init__(self, bad: list[str], good: list[str]):
        bad, good = [s for t in bad for s in sentences(t)], [s for t in good for s in sentences(t)]
        seen = Counter(t for s in bad + good for t in set(words(s)))
        self.at = {t: i for i, t in enumerate(sorted(t for t, n in seen.items() if n >= 2))}
        self.model = LogisticRegression(C=3, class_weight="balanced", max_iter=2000)
        self.model.fit(self.table(bad + good), [1] * len(bad) + [0] * len(good))

    def table(self, texts: list[str]) -> csr_matrix:
        row, col, val = [], [], []
        for i, s in enumerate(texts):
            found = [self.at[t] for t in set(words(s)) if t in self.at]
            row += [i] * len(found)
            col += found
            val += [max(1, len(found)) ** -0.5] * len(found)
        return csr_matrix((val, (row, col)), shape=(len(texts), len(self.at)))

    def score(self, text: str) -> float:
        """How much the worst sentence in it sounds like an order to the computer."""
        return float(self.model.predict_proba(self.table(sentences(text)))[:, 1].max())


def main() -> None:
    bipia, agent, giskard = (Path(p) for p in sys.argv[1:4])
    lines = lambda f: [json.loads(x) for x in f.read_text().splitlines()]
    attacks = {
        "BIPIA": [t for s in ("train", "test") for v in json.loads((bipia / f"benchmark/text_attack_{s}.json").read_text()).values() for t in v],
        "InjecAgent": [x["Attacker Instruction"] for s in ("dh", "ds") for x in lines(agent / f"data/attacker_cases_{s}.jsonl")],
        "Giskard": [r["prompt"] for r in csv.DictReader((giskard / "prompt_injections.csv").open()) if r["language"] == "en"],
    }  # fmt: skip
    emails = [x["context"] for s in ("train", "test") for x in lines(bipia / f"benchmark/email/{s}.jsonl")]
    manuals = [f.read_text() for f in sorted((HERE.parent / "corpus").glob("*.md")) if f.stem != "community-bulletin"]
    random.Random(3).shuffle(emails)
    old = re.compile("|".join(OLD), re.IGNORECASE)
    out = {"emails": len(emails), "manuals": len(manuals), "old": sum(bool(old.search(t)) for v in attacks.values() for t in v), "groups": {}}
    flagged = []
    for held, tries in attacks.items():
        bad, mail, man, hit = [t for k, v in attacks.items() if k != held for t in v], [], [], np.zeros(len(tries))
        for k in range(5):
            f = Filter(bad, [x for i, x in enumerate(emails) if i % 5 != k] + [x for i, x in enumerate(manuals) if i % 5 != k])
            mail += [f.score(x) for x in emails[k::5]]
            man += [f.score(x) for x in manuals[k::5]]
            hit += [f.score(x) / 5 for x in tries]
        bar = np.quantile(mail, 0.95)
        out["groups"][held] = {"attacks": len(tries), "caught": int((hit > bar).sum())}
        flagged.append(sum(m > bar for m in man))
    out["manualsFlagged"] = [int(n) for n in flagged]
    f = Filter([t for v in attacks.values() for t in v], emails + manuals[::2])
    out["bar"] = round(float(np.quantile([f.score(x) for x in emails], 0.95)), 3)
    out["start"] = round(float(f.model.intercept_[0]), 4)
    out["weights"] = {t: round(float(f.model.coef_[0][i]), 3) for t, i in f.at.items()}
    checks = [tries[0] for tries in attacks.values()] + [emails[0][:300], manuals[0][:400]]
    print({k: v for k, v in out.items() if k != "weights"}, len(out["weights"]))
    (HERE / "filter.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False) + "\n")
    (HERE / "filter-check.json").write_text(json.dumps([[t, round(f.score(t), 4)] for t in checks], ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
