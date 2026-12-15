"""Re-run the equivalence referee on the committed QPY dumps (results/e12/diag-v2).

Needs no AI models. For each 5-qubit output: the strict check (reported layout) and, if that
fails, the relabelled check (any placement). Writes results/e12/equivalence-v2.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from qiskit import qpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import referee

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results" / "e12" / "diag-v2"


def load(p: Path):
    with open(p, "rb") as f:
        return qpy.load(f)[0]


rows = []
for p in sorted(D.glob("*.qpy")):
    m = re.match(r"(.+)-n(\d+)-s(\d+)-(.+)\.qpy", p.name)
    family, n, seed, arm = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    if arm == "input":
        continue
    qc = load(D / f"{family}-n{n}-s{seed}-input.qpy")
    out = load(p)
    fid = referee.layout_aware_fidelity(qc, out, seed=seed)
    rec = {"family": family, "qubits": n, "seed": seed, "method": arm, "strict_fidelity": fid,
           "reported_initial": out.layout.initial_index_layout(filter_ancillas=True),
           "reported_final": out.layout.final_index_layout(filter_ancillas=True)}
    if fid < 1 - 1e-6:
        rec["equivalent_under"] = referee.relabelled_equivalence(qc, out, seed=seed)
    rec["verdict"] = ("equivalent" if fid >= 1 - 1e-6 else
                      "gates correct, reported layout wrong" if rec["equivalent_under"] else "not equivalent")
    rows.append(rec)
    print(f"{p.name:48s} {rec['verdict']}", flush=True)

tally: dict[str, dict[str, int]] = {}
for r in rows:
    tally.setdefault(r["method"], {}).setdefault(r["verdict"], 0)
    tally[r["method"]][r["verdict"]] += 1
out = ROOT / "results" / "e12" / "equivalence-v2.json"
out.write_text(json.dumps({"tally": tally, "rows": rows}, indent=1))
print(json.dumps(tally, indent=1))
