import itertools
import time

import stim


def _cx_blocks(text):
    """Return (lines, starts) where starts[k] is the line index of the k-th CX layer."""
    lines = text.strip().splitlines()
    starts = [
        i
        for i in range(len(lines) - 1)
        if lines[i].startswith("CX ") and lines[i + 1].startswith("DEPOLARIZE2")
    ]
    return lines, starts


def _reorder_rounds(text, perms):
    """Reorder the four (CX, DEPOLARIZE2) blocks inside each round.

    perms[r][slot] gives the original block index placed into `slot` of round r.
    Only those CX/DEPOLARIZE2 line pairs move; every other line stays in place.
    """
    lines, starts = _cx_blocks(text)
    blocks = [(lines[i], lines[i + 1]) for i in starts]
    out = list(lines)
    num_rounds = len(starts) // 4
    for r in range(num_rounds):
        base = 4 * r
        for slot in range(4):
            cx, dep = blocks[base + perms[r][slot]]
            pos = starts[base + slot]
            out[pos] = cx
            out[pos + 1] = dep
    return "\n".join(out) + "\n"


def _valid_circuit(text):
    """Return the stim circuit if detectors are deterministic and distance is 3, else None."""
    try:
        circuit = stim.Circuit(text)
        circuit.detector_error_model()  # raises if any detector is non-deterministic
        if len(circuit.shortest_graphlike_error()) == 3:
            return circuit
    except Exception:
        pass
    return None


def solve():
    perms = list(itertools.permutations(range(4)))
    _, starts = _cx_blocks(CIRCUIT_TEXT)
    num_rounds = len(starts) // 4
    start_time = time.time()

    # First try the same CX-layer order in every round.
    for p in perms:
        circuit = _valid_circuit(_reorder_rounds(CIRCUIT_TEXT, [p] * num_rounds))
        if circuit is not None:
            return circuit

    # Fallback: allow a different CX-layer order per round, within a time budget.
    for combo in itertools.product(perms, repeat=num_rounds):
        if time.time() - start_time > 100:
            break
        circuit = _valid_circuit(_reorder_rounds(CIRCUIT_TEXT, list(combo)))
        if circuit is not None:
            return circuit

    raise RuntimeError("No CX-layer ordering found that yields circuit distance 3.")
