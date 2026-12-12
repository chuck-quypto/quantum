"""Baseline: Cuccaro ripple-carry adder (arXiv:quant-ph/0410184). 2n Toffolis, one ancilla."""
from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(2 * n + 2)
    a = list(range(n)); b = list(range(n, 2 * n)); z = 2 * n; c0 = 2 * n + 1

    def maj(x, y, w): c.cx(w, y); c.cx(w, x); c.ccx(x, y, w)
    def uma(x, y, w): c.ccx(x, y, w); c.cx(w, x); c.cx(x, y)

    maj(c0, b[0], a[0])
    for i in range(1, n):
        maj(a[i - 1], b[i], a[i])
    c.cx(a[n - 1], z)
    for i in range(n - 1, 0, -1):
        uma(a[i - 1], b[i], a[i])
    uma(c0, b[0], a[0])
    return c
