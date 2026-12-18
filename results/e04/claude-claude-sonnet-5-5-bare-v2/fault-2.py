import itertools
import time

import stim


def _build(lines, rounds, perms):
    new = list(lines)
    for slots, perm in zip(rounds, perms):
        originals = [(lines[i], lines[i + 1]) for i in slots]
        for j, i in enumerate(slots):
            cx, dep = originals[perm[j]]
            new[i] = cx
            new[i + 1] = dep
    return stim.Circuit("\n".join(new))


def _good(circ):
    try:
        circ.detector_error_model()  # raises if detectors are non-deterministic
        return len(circ.shortest_graphlike_error()) == 3
    except Exception:
        return False


def solve():
    lines = CIRCUIT_TEXT.strip().split("\n")
    cx_idx = [i for i, l in enumerate(lines) if l.startswith("CX ")]
    rounds = [cx_idx[i:i + 4] for i in range(0, len(cx_idx), 4)]
    perms_all = list(itertools.permutations(range(4)))

    # Same ordering in every round (the natural fix).
    for p in perms_all:
        circ = _build(lines, rounds, [p] * len(rounds))
        if _good(circ):
            return circ

    # Fallback: independent orderings per round.
    start = time.time()
    for combo in itertools.product(perms_all, repeat=len(rounds)):
        if time.time() - start > 90:
            break
        circ = _build(lines, rounds, combo)
        if _good(circ):
            return circ

    return stim.Circuit(CIRCUIT_TEXT)
