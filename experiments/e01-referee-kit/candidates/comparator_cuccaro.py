"""Baseline: comparator from the carry of (NOT a) + b, computed and uncomputed with Cuccaro's MAJ chain. 2n Toffolis."""
from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(2 * n + 2)
    a = list(range(n)); b = list(range(n, 2 * n)); flag = 2 * n; c0 = 2 * n + 1

    def maj(x, y, w): c.cx(w, y); c.cx(w, x); c.ccx(x, y, w)
    def unmaj(x, y, w): c.ccx(x, y, w); c.cx(w, x); c.cx(w, y)

    for q in a:
        c.x(q)
    chain = [(c0, b[0], a[0])] + [(a[i - 1], b[i], a[i]) for i in range(1, n)]
    for g in chain:
        maj(*g)
    c.cx(a[n - 1], flag)
    for g in reversed(chain):
        unmaj(*g)
    for q in a:
        c.x(q)
    return c
