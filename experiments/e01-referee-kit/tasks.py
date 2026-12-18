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


def multiplier(n: int) -> Spec:
    """a: qubits 0..n-1, b: qubits n..2n-1, p: qubits 2n..4n-1 (start at zero).
    Afterwards a and b are unchanged and p holds the 2n-bit product a * b."""
    a = Register("a", list(range(n)))
    b = Register("b", list(range(n, 2 * n)))
    p = Register("p", list(range(2 * n, 4 * n)))
    return Spec(inputs=[a, b], outputs=[a, b, p], expect=lambda v: {"a": v["a"], "b": v["b"], "p": v["a"] * v["b"]})


def square(n: int) -> Spec:
    """a: qubits 0..n-1, s: qubits n..3n-1 (start at zero).
    Afterwards a is unchanged and s holds the 2n-bit square a * a."""
    a = Register("a", list(range(n)))
    s = Register("s", list(range(n, 3 * n)))
    return Spec(inputs=[a], outputs=[a, s], expect=lambda v: {"a": v["a"], "s": v["a"] * v["a"]})


LOOKUP_WIDTH = 8


def lookup_table(n: int) -> list[int]:
    """The fixed table for the lookup task at address width n: 2**n entries of 8 bits."""
    return [((x * 0x9E3779B1 + n * 0x7F4A7C15) % (1 << 32)) >> 24 for x in range(1 << n)]


def lookup(n: int) -> Spec:
    """x: qubits 0..n-1 (the address, bit i is qubit i), out: the next 8 qubits (start at zero).
    Afterwards x is unchanged and out holds the table entry
    T_n[x] = ((x * 0x9E3779B1 + n * 0x7F4A7C15) mod 2**32) >> 24 (out bit k is bit k of the entry)."""
    x = Register("x", list(range(n)))
    out = Register("out", list(range(n, n + LOOKUP_WIDTH)))

    def expect(v):
        import numpy as np

        table = np.array(lookup_table(n), dtype=np.int64)
        return {"x": v["x"], "out": table[v["x"]]}

    return Spec(inputs=[x], outputs=[x, out], expect=expect)


def majority(n: int) -> Spec:
    """x: qubits 0..n-1, flag: qubit n (starts at zero).
    Afterwards x is unchanged and flag = 1 exactly when more than half of the bits of x are 1
    (a tie, possible for even n, gives 0)."""
    x = Register("x", list(range(n)))
    flag = Register("flag", [n])

    def expect(v):
        import numpy as np

        ones = np.zeros_like(v["x"])
        for i in range(n):
            ones += (v["x"] >> i) & 1
        return {"x": v["x"], "flag": (2 * ones > n).astype("int64")}

    return Spec(inputs=[x], outputs=[x, flag], expect=expect)


TASKS = {"adder": adder, "comparator": comparator, "popcount": popcount,
         "multiplier": multiplier, "square": square, "lookup": lookup, "majority": majority}

# Sizes per task: (checked on every input, checked on random inputs, sizes the score is summed over).
# Version 2 tasks (multiplier, square, lookup, majority; added 18 December 2026) have their own sizes so
# that every checked value fits in 62 bits and the lookup tables stay small enough to check exhaustively.
SIZES = {
    "adder": (SIZES_EXHAUSTIVE, SIZES_SAMPLED, REPORT_AT),
    "comparator": (SIZES_EXHAUSTIVE, SIZES_SAMPLED, REPORT_AT),
    "popcount": (SIZES_EXHAUSTIVE, SIZES_SAMPLED, REPORT_AT),
    "multiplier": ([1, 2, 3, 4, 5, 6, 7, 8], [12, 16], [8, 16]),
    "square": ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [16, 24], [8, 16]),
    "lookup": ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [], [6, 10]),
    "majority": ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [24, 32], [8, 32]),
}
V2_TASKS = ["multiplier", "square", "lookup", "majority"]

DESCRIPTIONS = {name: fn.__doc__ for name, fn in TASKS.items()}
