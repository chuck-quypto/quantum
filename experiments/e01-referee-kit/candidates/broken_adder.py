"""Negative control: drops the last carry. The referee must reject this."""
from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(2 * n + 1)
    for i in range(n):
        c.cx(i, n + i)
    return c
