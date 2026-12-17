"""E6: direct paired comparison (McNemar) of two saved-logit files on the same Willow shots. CPU only.

Each --pair is NAME A.npy B.npy; a negative diff means A made fewer errors than B. Example:
  python experiments/e06-willow-finetune/matched.py --folder <r10> --out results/e06/long/matched.json \
    --pair synthetic-vs-plain-s0 A-test-logits.npy B-test-logits.npy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[1]):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from qwb.referees import stats  # noqa: E402
from willow_data import load_willow_folder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True, help="Willow d7_at_q6_7/Z/r10")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "A", "B"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    split = load_willow_folder(args.folder)
    y = (split.obs_test if args.split == "test" else split.obs_val)[:, 0].astype(bool)

    def wrong(path: str) -> np.ndarray:
        logits = np.load(path)
        if logits.shape != y.shape:
            raise ValueError(f"{path}: {logits.shape} logits for {y.shape} shots")
        return (logits >= 0) != y

    pairs = {}
    for name, a, b in args.pair:
        wa, wb = wrong(a), wrong(b)
        pairs[name] = {"a": Path(a).name, "b": Path(b).name, "a_errors": int(wa.sum()), "b_errors": int(wb.sum()),
                       "diff": int(wa.sum()) - int(wb.sum()), "mcnemar": stats.mcnemar(wa, wb)}
        print(f"{name}: {wa.sum()} vs {wb.sum()} errors, p={pairs[name]['mcnemar']['p_value']:.3g}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"experiment": args.folder.name, "split": args.split, "shots": len(y),
                                    "pairs": pairs}, indent=1) + "\n")


if __name__ == "__main__":
    main()
