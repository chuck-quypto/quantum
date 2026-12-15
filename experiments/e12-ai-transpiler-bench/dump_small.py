"""Dump the 5-qubit equivalence-suite outputs of every arm as QPY, so the referee
failures can be diagnosed on a machine without the AI models."""
from __future__ import annotations

import sys
from pathlib import Path

from qiskit import qpy
from qiskit_ibm_runtime.fake_provider import FakeTorino

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as e12

ROOT = Path(__file__).resolve().parents[2]
out_dir = ROOT / "results" / "e12" / "diag-v2"
out_dir.mkdir(parents=True, exist_ok=True)
seeds = [0, 1, 2]
arms = e12.Arms(FakeTorino(), seeds, include_ai=True)
for family, n, seed, qc in e12.build_suite(seeds, e12.SMALL_SIZES):
    with open(out_dir / f"{family}-n{n}-s{seed}-input.qpy", "wb") as f:
        qpy.dump(qc, f)
    for name in arms.pms:
        try:
            out, _ = arms.run(name, seed, qc)
        except Exception as e:  # noqa: BLE001
            print(family, seed, name, "ERROR", e)
            continue
        with open(out_dir / f"{family}-n{n}-s{seed}-{name}.qpy", "wb") as f:
            qpy.dump(out, f)
print("DUMP_DONE")
