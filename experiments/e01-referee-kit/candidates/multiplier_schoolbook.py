"""Baseline: schoolbook multiplication. For each bit a[i], AND it with every bit of b into
temporaries, add them into p[i : i + n] with the carry going into p[i + n], then erase the
temporaries. About 2 n^2 Toffolis and 2n - 1 ancillas."""
from qwb.referees.reversible import ReversibleCircuit


def add_into(c, a, b, carry, temps):
    """b += a for equal-length lists, carry-out into the zero qubit `carry`. temps: len(a) - 1 zero qubits.
    Gidney's temporary-AND adder: len(a) Toffolis."""
    n = len(a)
    t = list(temps[: n - 1]) + [carry]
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


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(4 * n + 2 * n - 1)
    a = list(range(n)); b = list(range(n, 2 * n)); p = list(range(2 * n, 4 * n))
    t = list(range(4 * n, 5 * n)); temps = list(range(5 * n, 6 * n - 1))
    for i in range(n):
        for j in range(n):
            c.and_compute(a[i], b[j], t[j])
        add_into(c, t, p[i:i + n], p[i + n] if i + n < 2 * n else None, temps)
        for j in range(n):
            c.and_uncompute(a[i], b[j], t[j])
    return c
