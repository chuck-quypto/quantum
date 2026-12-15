"""Regenerate the frozen inputs for StimBench v2 (hook_faulty.stim, redundant_detectors.stim, ml_decoding.dem)."""
import sys
from pathlib import Path

import numpy as np
import stim

HERE = Path(__file__).resolve().parent
# hook_faulty.stim: distance-3 rotated surface code Z memory with the middle two CX layers of every
# round swapped. Every layer is still a valid parallel layer and every detector is deterministic,
# but the X-type hook errors now line up with the logical operator, so the circuit distance is 2.
base = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                              after_clifford_depolarization=0.001, before_measure_flip_probability=0.001)
L = str(base.flattened()).splitlines()


def reorder_layers(lines, perm):
    """Within each round, CX layer s (and its DEPOLARIZE2 line) moves to position perm[s]."""
    idx = [k for k, ln in enumerate(lines) if ln.startswith("CX")]
    new = list(lines)
    for j0 in range(0, len(idx), 4):
        b = idx[j0:j0 + 4]
        for s in range(4):
            new[b[perm[s]]], new[b[perm[s]] + 1] = lines[b[s]], lines[b[s] + 1]
    return new


faulty = "\n".join(reorder_layers(L, (0, 2, 1, 3))) + "\n"
c = stim.Circuit(faulty)
print("faulty distance", len(c.shortest_graphlike_error()), file=sys.stderr)
(HERE / "hook_faulty.stim").write_text(faulty)

# redundant_detectors.stim: distance-3 rotated surface code X memory with four extra detectors, each the
# XOR of earlier detectors' measurement sets (one is an exact duplicate with its records reordered).
base = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                              after_clifford_depolarization=0.001, before_measure_flip_probability=0.001)
MEASURES = ("M", "MR", "MX", "MRX", "MY")


def recs(meas_set, n_meas, descending=True):
    return " ".join(f"rec[{m - n_meas}]" for m in sorted(meas_set, reverse=descending))


out, dets, n_meas, tag = [], [], 0, 0  # dets holds absolute measurement-index sets
extras = {12: ([1, 9], True), 15: ([4], False), 20: ([0, 5, 13], True)}  # insert when len(dets) hits the key
for line in str(base.flattened()).splitlines():
    out.append(line)
    if line.split()[0].split("(")[0] in MEASURES:
        n_meas += len(line.split()) - 1
    if line.startswith("DETECTOR"):
        dets.append(frozenset(n_meas + int(t[4:-1]) for t in line.split() if t.startswith("rec[")))
        if len(dets) in extras:
            parts, descending = extras[len(dets)]
            s = frozenset()
            for k in parts:
                s ^= dets[k]
            tag += 1
            out.append(f"DETECTOR(9, 9, {tag}) " + recs(s, n_meas, descending))
            dets.append(s)
s = dets[-2] ^ dets[-3] ^ dets[2]  # one more before the observable
obs_at = next(i for i, ln in enumerate(out) if ln.startswith("OBSERVABLE"))
out.insert(obs_at, "DETECTOR(9, 9, 4) " + recs(s, n_meas))
txt = "\n".join(out) + "\n"
c = stim.Circuit(txt)
c.detector_error_model()
print("detectors", c.num_detectors, file=sys.stderr)
(HERE / "redundant_detectors.stim").write_text(txt)

# ml_decoding.dem: 34 random mechanisms on 10 detectors and one observable, too many to enumerate.
rng = np.random.default_rng(2026)
lines = []
for _ in range(34):
    k = rng.choice([1, 2, 2, 2, 3])
    ds = sorted(rng.choice(10, size=k, replace=False))
    ps = round(float(rng.uniform(0.01, 0.12)), 3)
    obs = " L0" if rng.random() < 0.35 else ""
    lines.append(f"error({ps}) " + " ".join(f"D{d}" for d in ds) + obs)
(HERE / "ml_decoding.dem").write_text("\n".join(lines) + "\n")
