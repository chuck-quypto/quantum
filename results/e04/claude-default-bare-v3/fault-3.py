import stim
import numpy as np

CIRCUIT = """QUBIT_COORDS(1, 1) 1
QUBIT_COORDS(2, 0) 2
QUBIT_COORDS(3, 1) 3
QUBIT_COORDS(5, 1) 5
QUBIT_COORDS(1, 3) 8
QUBIT_COORDS(2, 2) 9
QUBIT_COORDS(3, 3) 10
QUBIT_COORDS(4, 2) 11
QUBIT_COORDS(5, 3) 12
QUBIT_COORDS(6, 2) 13
QUBIT_COORDS(0, 4) 14
QUBIT_COORDS(1, 5) 15
QUBIT_COORDS(2, 4) 16
QUBIT_COORDS(3, 5) 17
QUBIT_COORDS(4, 4) 18
QUBIT_COORDS(5, 5) 19
QUBIT_COORDS(4, 6) 25
RX 1 3 5 8 10 12 15 17 19
Z_ERROR(0.004) 1 3 5 8 10 12 15 17 19
R 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
DEPOLARIZE1(0.004) 1 3 5 8 10 12 15 17 19
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
DEPOLARIZE1(0.004) 1 3 5 8 10 12 15 17 19
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
CZ 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE2(0.002) 2 3 16 17 11 12 15 14 10 9 19 18
DEPOLARIZE1(0.0002) 1 5 8 13 25
TICK
H 3 17 12 14 9 18
DEPOLARIZE1(0.0002) 3 17 12 14 9 18 1 2 5 8 10 11 13 15 16 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
CZ 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE2(0.002) 2 1 16 15 11 10 8 14 3 9 12 18
DEPOLARIZE1(0.0002) 5 13 17 19 25
TICK
H 1 15 10 14 9 18
DEPOLARIZE1(0.0002) 1 15 10 14 9 18 2 3 5 8 11 12 13 16 17 19 25
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
CZ 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE2(0.002) 16 10 11 5 25 19 8 9 17 18 12 13
DEPOLARIZE1(0.0002) 1 2 3 14 15
TICK
H 10 5 19 9 18 13
DEPOLARIZE1(0.0002) 10 5 19 9 18 13 1 2 3 8 11 12 14 15 16 17 25
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
CZ 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE2(0.002) 16 8 11 3 25 17 1 9 10 18 5 13
DEPOLARIZE1(0.0002) 2 12 14 15 19
TICK
H 8 3 17 9 18 13
DEPOLARIZE1(0.0002) 8 3 17 9 18 13 1 2 5 10 11 12 14 15 16 19 25
TICK
H 2 11 16 25
DEPOLARIZE1(0.0002) 2 11 16 25 1 3 5 8 9 10 12 13 14 15 17 18 19
TICK
X_ERROR(0.01) 2 9 11 13 14 16 18 25
MR 2 9 11 13 14 16 18 25
X_ERROR(0.004) 2 9 11 13 14 16 18 25
Z_ERROR(0.01) 1 3 5 8 10 12 15 17 19
MX 1 3 5 8 10 12 15 17 19
OBSERVABLE_INCLUDE(0) rec[-3] rec[-6] rec[-9]
"""


def _observable_masks(circuit):
    """Bitmask of absolute measurement indices for each observable."""
    obs = {}
    count = 0
    for inst in circuit.flattened():
        if inst.name == "OBSERVABLE_INCLUDE":
            idx = int(inst.gate_args_copy()[0])
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    obs[idx] = obs.get(idx, 0) ^ (1 << (count + t.value))
        else:
            count += stim.Circuit(str(inst)).num_measurements
    return list(obs.values())


def _reduce(v, basis):
    """Reduce v against an xor basis keyed by highest set bit."""
    while v:
        h = v.bit_length() - 1
        if h not in basis:
            return v
        v ^= basis[h]
    return 0


def solve():
    circuit = stim.Circuit(CIRCUIT)
    n = circuit.num_measurements
    noiseless = circuit.without_noise()

    # Noiseless samples fill an affine space; deterministic parities are
    # exactly the vectors orthogonal to all sample differences.
    samples = noiseless.compile_sampler(seed=12345).sample(4000)
    diffs = samples ^ samples[0]
    diffs = np.unique(diffs, axis=0)

    # Row-reduce the differences (bit i = measurement i).
    pivots = {}  # pivot column -> row
    for row in diffs:
        v = 0
        for i in np.flatnonzero(row):
            v |= 1 << int(i)
        while v:
            h = v.bit_length() - 1
            if h not in pivots:
                pivots[h] = v
                break
            v ^= pivots[h]
    # Full reduction so each pivot column appears in only its own row.
    for p in sorted(pivots):
        for q in pivots:
            if q != p and (pivots[q] >> p) & 1:
                pivots[q] ^= pivots[p]

    # Nullspace basis: one vector per free column.
    null = []
    for f in range(n):
        if f in pivots:
            continue
        v = 1 << f
        for p, r in pivots.items():
            if (r >> f) & 1:
                v |= 1 << p
        null.append(v)

    # Keep nullspace vectors independent of the observable(s) and each other.
    basis = {}
    for o in _observable_masks(circuit):
        r = _reduce(o, basis)
        if r:
            basis[r.bit_length() - 1] = r
    detectors = []
    for v in null:
        r = _reduce(v, basis)
        if r:
            basis[r.bit_length() - 1] = r
            detectors.append(v)

    lines = []
    for v in detectors:
        recs = " ".join(f"rec[{i - n}]" for i in range(n) if (v >> i) & 1)
        lines.append("DETECTOR " + recs)

    return CIRCUIT.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


if __name__ == "__main__":
    out = solve()
    c = stim.Circuit(out)
    print(c.num_detectors)
    c.detector_error_model()
