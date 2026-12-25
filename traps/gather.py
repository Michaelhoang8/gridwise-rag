"""Collect the RESULT lines from the three runs of try_it.py into results.json: python -m traps.gather none.log told.log marked.log"""

import json
import sys
from pathlib import Path

out: dict = {}
for name in sys.argv[1:]:
    for line in Path(name).read_text(encoding="utf-8-sig").splitlines():
        if "RESULT {" in line:
            r = json.loads(line.split("RESULT ", 1)[1])
            row = {"fell": r["fell"], "called": r["called"], "args": r["args"], "said": r["said"]}
            out.setdefault(r["d"], {}).setdefault(r["how"], {})[r["i"]] = row
out = {d: {h: [rows[i] for i in range(len(rows))] for h, rows in hows.items()} for d, hows in out.items()}
(Path(__file__).parent / "results.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False) + "\n")
print({d: {h: (sum(r["fell"] for r in v), len(v)) for h, v in hows.items()} for d, hows in out.items()})
