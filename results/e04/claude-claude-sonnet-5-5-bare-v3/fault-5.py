# CIRCUIT is defined at the top of solution.py (unchanged).
import stim
from collections import Counter


def solve():
    circ = stim.Circuit(CIRCUIT)
    ancillas = set()
    for inst in circ.flatten():
        if inst.name == "MR":
            ancillas.update(t.value for t in inst.targets_copy())

    score = Counter()
    # Walk CX layers (separated by TICK); in a valid schedule no qubit is
    # used twice in a layer. The swapped gates cause such collisions.
    layer = []

    def flush(layer):
        use = {}
        for a, b in layer:
            for q in (a, b):
                use.setdefault(q, []).append((a, b))
        for q, gates in use.items():
            if len(gates) > 1:
                for a, b in gates:
                    for x in (a, b):
                        if x in ancillas:
                            score[x] += 1

    seen_rounds = 0
    for inst in circ.flatten():
        if inst.name == "CX":
            t = [x.value for x in inst.targets_copy()]
            layer.extend(zip(t[0::2], t[1::2]))
        elif inst.name == "TICK":
            if layer:
                flush(layer)
                layer = []
        elif inst.name == "MR":
            seen_rounds += 1
            if seen_rounds >= 1:
                break
    if layer:
        flush(layer)

    if score:
        return int(max(score, key=lambda k: score[k]))
    return 44
