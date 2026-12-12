"""Baseline: count ones by a controlled increment per input bit. About n*(w-1) Toffolis for a w-bit counter."""
import math

from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    w = max(1, math.ceil(math.log2(n + 1)))
    c = ReversibleCircuit(n + w + max(0, w - 1))
    x = list(range(n)); r = list(range(n, n + w)); t = list(range(n + w, n + w + w - 1))

    for ctrl in x:
        # carries: t[0] = ctrl & r[0], t[j] = t[j-1] & r[j]
        prev = ctrl
        for j in range(w - 1):
            c.and_compute(prev, r[j], t[j]); prev = t[j]
        for j in range(w - 1, 0, -1):
            c.cx(t[j - 1], r[j])
            c.and_uncompute(t[j - 2] if j >= 2 else ctrl, r[j - 1], t[j - 1])
        c.cx(ctrl, r[0])
    return c
