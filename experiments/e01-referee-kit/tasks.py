"""Task definitions for E1. Each task fixes a qubit layout and a specification.

A candidate is a Python file defining `build(n) -> ReversibleCircuit` for the task's
layout. It may use any number of extra ancilla qubits after the fixed registers,
and must return every ancilla to zero.
"""
from __future__ import annotations

import math

from qwb.referees.reversible import Register, Spec

SIZES_EXHAUSTIVE = [1, 2, 3, 4, 5, 6, 7, 8]
SIZES_SAMPLED = [16, 32]
REPORT_AT = [8, 32]


def adder(n: int) -> Spec:
    """a: qubits 0..n-1, b: qubits n..2n-1, carry: qubit 2n (starts at zero).
    Afterwards a is unchanged and (b, carry) holds a + b as an (n+1)-bit number."""
    a = Register("a", list(range(n)))
    b = Register("b", list(range(n, 2 * n)))
    out = Register("sum", list(range(n, 2 * n + 1)))
    return Spec(inputs=[a, b], outputs=[a, out], expect=lambda v: {"a": v["a"], "sum": v["a"] + v["b"]})


def comparator(n: int) -> Spec:
    """a: qubits 0..n-1, b: qubits n..2n-1, flag: qubit 2n (starts at zero).
    Afterwards a and b are unchanged and flag = 1 exactly when a < b."""
    a = Register("a", list(range(n)))
    b = Register("b", list(range(n, 2 * n)))
    flag = Register("flag", [2 * n])
    return Spec(inputs=[a, b], outputs=[a, b, flag],
                expect=lambda v: {"a": v["a"], "b": v["b"], "flag": (v["a"] < v["b"]).astype("int64")})


def popcount_width(n: int) -> int:
    return max(1, math.ceil(math.log2(n + 1)))


def popcount(n: int) -> Spec:
    """x: qubits 0..n-1, count: the next ceil(log2(n+1)) qubits (start at zero).
    Afterwards x is unchanged and count holds the number of ones in x."""
    w = popcount_width(n)
    x = Register("x", list(range(n)))
    c = Register("count", list(range(n, n + w)))

    def expect(v):
        import numpy as np

        ones = np.zeros_like(v["x"])
        for i in range(n):
            ones += (v["x"] >> i) & 1
        return {"x": v["x"], "count": ones}

    return Spec(inputs=[x], outputs=[x, c], expect=expect)


TASKS = {"adder": adder, "comparator": comparator, "popcount": popcount}

DESCRIPTIONS = {name: fn.__doc__ for name, fn in TASKS.items()}
