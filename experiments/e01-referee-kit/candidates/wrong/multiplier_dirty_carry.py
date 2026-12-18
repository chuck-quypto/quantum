"""Negative control: schoolbook multiplication that adds each row with its carry going into a spare
qubit and then copies the carry into the product. The product is right, but the spare qubit is
left holding the last carry. The referee must reject it (dirty ancilla)."""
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
    c = ReversibleCircuit(4 * n + 2 * n)
    a = list(range(n)); b = list(range(n, 2 * n)); p = list(range(2 * n, 4 * n))
    t = list(range(4 * n, 5 * n)); temps = list(range(5 * n, 6 * n - 1)); spare = 6 * n - 1
    for i in range(n):
        for j in range(n):
            c.and_compute(a[i], b[j], t[j])
        add_into(c, t, p[i:i + n], spare, temps)
        c.cx(spare, p[i + n])  # copies the carry out, but the spare qubit is never cleared
        for j in range(n):
            c.and_uncompute(a[i], b[j], t[j])
    return c
