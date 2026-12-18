from collections import Counter

# CIRCUIT is the string constant already defined at the top of this file.


def _parse(text):
    """Return (layers, ancillas) for the first round's four CX layers.

    Each layer is a list of (ancilla, data) pairs.
    """
    data = None
    ancillas = None
    cx_lines = []
    for raw in text.strip().splitlines():
        parts = raw.split()
        if not parts:
            continue
        name, args = parts[0], parts[1:]
        if name == "R" and data is None:
            data = {int(x) for x in args}
        elif name == "MR" and ancillas is None:
            ancillas = {int(x) for x in args}
        elif name == "CX" and len(cx_lines) < 4:
            cx_lines.append([int(x) for x in args])

    layers = []
    for vals in cx_lines:
        layer = []
        for a, b in zip(vals[0::2], vals[1::2]):
            if a in ancillas and b in data:
                layer.append((a, b))
            elif b in ancillas and a in data:
                layer.append((b, a))
        layers.append(layer)
    return layers, ancillas


def _collisions(layers):
    """Count data qubits touched more than once within the same CX layer."""
    total = 0
    for layer in layers:
        counts = Counter(d for _, d in layer)
        total += sum(c - 1 for c in counts.values() if c > 1)
    return total


def _swap_layers(layers, anc, i, j):
    """Swap the CX layers of two gates belonging to `anc`; None if not possible."""
    new = [list(layer) for layer in layers]
    pi = [k for k, (a, _) in enumerate(new[i]) if a == anc]
    pj = [k for k, (a, _) in enumerate(new[j]) if a == anc]
    if not pi or not pj:
        return None
    ki, kj = pi[0], pj[0]
    di, dj = new[i][ki][1], new[j][kj][1]
    new[i][ki] = (anc, dj)
    new[j][kj] = (anc, di)
    return new


def solve() -> int:
    layers, ancillas = _parse(CIRCUIT)

    # Ancillas whose CX gates share a data qubit within one layer are the
    # only ones the swap could have touched; a swap is the fault if it
    # removes every such collision.
    bad = Counter()
    for layer in layers:
        counts = Counter(d for _, d in layer)
        for a, d in layer:
            if counts[d] > 1:
                bad[a] += 1

    initial = _collisions(layers)
    candidates = sorted(bad) if bad else sorted(ancillas)

    if initial > 0:
        for anc in candidates:
            for i in range(4):
                for j in range(i + 1, 4):
                    trial = _swap_layers(layers, anc, i, j)
                    if trial is not None and _collisions(trial) == 0:
                        return int(anc)

    if bad:
        return int(max(bad, key=bad.get))
    raise RuntimeError("could not identify the swapped ancilla")
