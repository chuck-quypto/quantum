"""Baseline: Gidney's adder with temporary logical ANDs (arXiv:1709.06648). n Toffolis, n-1 ancillas."""
from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(3 * n)
    a = list(range(n)); b = list(range(n, 2 * n)); z = 2 * n
    t = [2 * n + 1 + i for i in range(n - 1)] + [z]  # t[i] holds the carry out of bit i; the last carry is the output

    c.and_compute(a[0], b[0], t[0])
    for i in range(1, n):
        c.cx(t[i - 1], a[i]); c.cx(t[i - 1], b[i])
        c.and_compute(a[i], b[i], t[i])
        c.cx(t[i - 1], t[i])
    for i in range(n - 1, 0, -1):
        if i < n - 1:
            c.cx(t[i - 1], t[i])
            c.and_uncompute(a[i], b[i], t[i])
        c.cx(t[i - 1], a[i])
        c.cx(a[i], b[i])
    if n > 1:
        c.and_uncompute(a[0], b[0], t[0])
    c.cx(a[0], b[0])
    return c
