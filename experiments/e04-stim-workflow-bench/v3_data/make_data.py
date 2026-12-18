"""Regenerate the frozen input for StimBench v3: correlated_d5.stim.

A distance-5 rotated surface code Z memory (5 rounds, uniform noise 0.001) with five extra
CORRELATED_ERROR(0.0002) instructions on 2 to 4 random data qubits at random TICKs (seed 2).
With seed 2 the circuit-level distance drops to 4, while shortest_graphlike_error still says 5
because the shortcut uses an error that flips more than two detectors.
"""
import random
import sys
from pathlib import Path

import stim

HERE = Path(__file__).resolve().parent


def make(seed: int = 2) -> stim.Circuit:
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5,
                               after_clifford_depolarization=0.001, before_round_data_depolarization=0.001,
                               before_measure_flip_probability=0.001, after_reset_flip_probability=0.001).flattened()
    coords = c.get_final_qubit_coordinates()
    data = [q for q in coords if coords[q][0] % 2 == 1 and coords[q][1] % 2 == 1]
    rng = random.Random(seed)
    lines = str(c).splitlines()
    ticks = [i for i, ln in enumerate(lines) if ln == "TICK"]
    extra: dict[int, list[str]] = {}
    for _ in range(5):
        pos = rng.choice(ticks[3:-3])
        n = rng.choice([2, 3, 3, 4])
        qs = rng.sample(data, n)
        pauli = rng.choice("XXZY")
        extra.setdefault(pos, []).append("CORRELATED_ERROR(0.0002) " + " ".join(f"{pauli}{q}" for q in qs))
    out = []
    for i, ln in enumerate(lines):
        out.append(ln)
        out.extend(extra.get(i, []))
    return stim.Circuit("\n".join(out))


if __name__ == "__main__":
    c = make()
    (HERE / "correlated_d5.stim").write_text(str(c) + "\n")
    print("graphlike", len(c.shortest_graphlike_error(ignore_ungraphlike_errors=True)), file=sys.stderr)
