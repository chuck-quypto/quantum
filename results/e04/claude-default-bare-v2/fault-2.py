import itertools
import time

import stim


def _build(lines, rounds, perms):
    new_lines = list(lines)
    for slots, perm in zip(rounds, perms):
        originals = [(lines[i], lines[i + 1]) for i in slots]
        for slot, src in zip(slots, perm):
            new_lines[slot] = originals[src][0]
            new_lines[slot + 1] = originals[src][1]
    return "\n".join(new_lines)


def _check(text):
    try:
        c = stim.Circuit(text)
        # Raises if any detector/observable is non-deterministic.
        c.detector_error_model(allow_gauge_detectors=False)
        err = c.shortest_graphlike_error()
        if len(err) == 3:
            return c
    except Exception:
        return None
    return None


def solve():
    start = time.time()
    text = CIRCUIT_TEXT  # noqa: F821 (defined by the grader)
    lines = text.split("\n")

    # Find the CX layers (each CX line followed by its DEPOLARIZE2 line).
    cx_idx = [
        i
        for i, ln in enumerate(lines)
        if ln.strip().startswith("CX ")
        and i + 1 < len(lines)
        and lines[i + 1].strip().startswith("DEPOLARIZE2")
    ]
    rounds = [cx_idx[i:i + 4] for i in range(0, len(cx_idx), 4)]
    rounds = [r for r in rounds if len(r) == 4]

    perms = list(itertools.permutations(range(4)))

    # First: same reordering in every round.
    for p in perms:
        c = _check(_build(lines, rounds, [p] * len(rounds)))
        if c is not None:
            return c

    # Fallback: independent reordering per round (time-limited).
    for combo in itertools.product(perms, repeat=len(rounds)):
        if time.time() - start > 100:
            break
        if len(set(combo)) == 1:
            continue
        c = _check(_build(lines, rounds, list(combo)))
        if c is not None:
            return c

    # Nothing found: return the original circuit as a last resort.
    return stim.Circuit(text)
