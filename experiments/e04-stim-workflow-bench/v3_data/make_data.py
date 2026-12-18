"""Regenerate the frozen inputs for StimBench v3: correlated_d5.stim, and (second batch) herald_rep.stim,
hook_hidden.stim and no_detectors.stim.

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


# ---- 18 December 2026, second batch -------------------------------------------------------------

def herald_rep(d: int = 5, rounds: int = 2, pe: float = 0.08, px: float = 0.01, pm: float = 0.01) -> stim.Circuit:
    """Bit-flip repetition code with heralded erasures on the data; each herald gets its own detector."""
    data = list(range(0, 2 * d, 2)); anc = list(range(1, 2 * d - 1, 2))
    c = stim.Circuit()
    c.append("R", data + anc)
    for r in range(rounds):
        c.append("HERALDED_ERASE", data, pe)
        for k in range(d):
            c.append("DETECTOR", [stim.target_rec(-d + k)])
        c.append("X_ERROR", data, px)
        c.append("TICK")
        c.append("CX", [x for a in anc for x in (a - 1, a)])
        c.append("CX", [x for a in anc for x in (a + 1, a)])
        c.append("X_ERROR", anc, pm)
        c.append("MR", anc)
        for k in range(len(anc)):
            t = [stim.target_rec(-len(anc) + k)]
            if r > 0:
                t.append(stim.target_rec(-2 * len(anc) - d + k))
            c.append("DETECTOR", t)
    c.append("M", data)
    for k in range(len(anc)):
        c.append("DETECTOR", [stim.target_rec(-d + k), stim.target_rec(-d + k + 1), stim.target_rec(-d - len(anc) + k)])
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return c


def _pairs(line):
    t = line.split()[1:]
    return [(int(t[i]), int(t[i + 1])) for i in range(0, len(t), 2)]


def hook_hidden(anc: int = 28, la: int = 1, lb: int = 2, seed: int = 7) -> stim.Circuit:
    """d=5 surface code Z memory in which one ancilla's CX gates in layers la and lb are swapped in every
    round (circuit distance 4), with qubits relabelled at random and all coordinates removed."""
    base = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5,
                                  after_clifford_depolarization=0.001, before_round_data_depolarization=0.001,
                                  before_measure_flip_probability=0.001,
                                  after_reset_flip_probability=0.001).flattened()
    lines = str(base).splitlines()
    cx = [i for i, ln in enumerate(lines) if ln.startswith("CX")]
    for j in range(0, len(cx), 4):
        for off in (0, 1):  # the CX line and the DEPOLARIZE2 line after it
            la_i, lb_i = cx[j + la] + off, cx[j + lb] + off
            head = lines[la_i].split()[0]
            A, B = _pairs(lines[la_i]), _pairs(lines[lb_i])
            ga = [p for p in A if anc in p]; gb = [p for p in B if anc in p]
            A = [p for p in A if anc not in p] + gb; B = [p for p in B if anc not in p] + ga
            lines[la_i] = head + " " + " ".join(f"{a} {b}" for a, b in A)
            lines[lb_i] = head + " " + " ".join(f"{a} {b}" for a, b in B)
    c = stim.Circuit("\n".join(lines))
    perm = list(range(c.num_qubits)); random.Random(seed).shuffle(perm)
    out = stim.Circuit()
    for inst in c:
        if inst.name in ("QUBIT_COORDS", "SHIFT_COORDS"):
            continue
        if inst.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            out.append(inst.name, inst.targets_copy(), [] if inst.name == "DETECTOR" else inst.gate_args_copy())
            continue
        tg = [stim.GateTarget(perm[t.value]) if t.is_qubit_target else t for t in inst.targets_copy()]
        out.append(inst.name, tg, inst.gate_args_copy())
    return out, perm[anc]


def no_detectors() -> stim.Circuit:
    """The noise-4 reference circuit (H-CZ-H with SI1000 noise, X-basis memory) with every DETECTOR removed."""
    sys.path.insert(0, str(HERE.parent))
    import tasks_v3
    ns: dict = {}
    exec(tasks_v3.SI_REF, ns)
    c = ns["solve"]()
    return stim.Circuit("\n".join(ln for ln in str(c).splitlines() if not ln.startswith("DETECTOR")))


if __name__ == "__main__":
    (HERE / "herald_rep.stim").write_text(str(herald_rep()) + "\n")
    hc, answer = hook_hidden()
    (HERE / "hook_hidden.stim").write_text(str(hc) + "\n")
    print("hook_hidden: ancilla", answer, "distance", len(hc.shortest_graphlike_error()), file=sys.stderr)
    (HERE / "no_detectors.stim").write_text(str(no_detectors()) + "\n")
