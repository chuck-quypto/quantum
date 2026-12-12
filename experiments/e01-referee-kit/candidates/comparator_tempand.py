"""Baseline: comparator with temporary logical ANDs. n Toffolis, n-1 ancillas."""
from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(3 * n)
    a = list(range(n)); b = list(range(n, 2 * n)); flag = 2 * n
    t = [2 * n + 1 + i for i in range(n - 1)] + [flag]

    for q in a:
        c.x(q)
    c.and_compute(a[0], b[0], t[0])
    for i in range(1, n):
        c.cx(t[i - 1], a[i]); c.cx(t[i - 1], b[i])
        c.and_compute(a[i], b[i], t[i])
        c.cx(t[i - 1], t[i])
    for i in range(n - 1, 0, -1):
        if i < n - 1:
            c.cx(t[i - 1], t[i])
            c.and_uncompute(a[i], b[i], t[i])
        c.cx(t[i - 1], a[i]); c.cx(t[i - 1], b[i])
    if n > 1:
        c.and_uncompute(a[0], b[0], t[0])
    for q in a:
        c.x(q)
    return c
