"""Negative control: schoolbook squaring that drops the diagonal terms a[i] AND a[i] (a Toffoli
with a repeated control is not allowed, so they were skipped). Computes a^2 minus the sum of a[i] 4^i.
The referee must reject it."""
from qwb.referees.reversible import ReversibleCircuit


DIAGONAL = False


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
    c = ReversibleCircuit(3 * n + 2 * n - 1)
    a = list(range(n)); s = list(range(n, 3 * n))
    t = list(range(3 * n, 4 * n)); temps = list(range(4 * n, 5 * n - 1))
    for i in range(n):
        for j in range(n):
            if j != i:
                c.and_compute(a[i], a[j], t[j])
            elif DIAGONAL:
                c.cx(a[i], t[j])  # a[i] AND a[i] is just a[i]
        add_into(c, t, s[i:i + n], s[i + n], temps)
        for j in range(n):
            if j != i:
                c.and_uncompute(a[i], a[j], t[j])
            elif DIAGONAL:
                c.cx(a[i], t[j])
    return c
