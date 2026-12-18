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


# The qrom task's table: 1,024 random bytes (numpy default_rng(20261218).integers(0, 256, 1024)), stated as data.
# The lookup task above states its table as a formula, and the 18 December search exploited that: its best
# circuit computes the formula with 40 Toffolis at n = 10 instead of looking anything up.
QROM_HEX = (
    "dcbe313831ce3d185145e97b79d2a335f7f945ac590d91d88e343585980c16d0"
    "df0da0498cf82c838d17bb77f8034c9418c84ebb16f5501e1e9695ef9d61332a"
    "8446e0fdd1f4b9fd2f9c7d5d729acb80d307cda8a1329b245e677003ac1e6a7a"
    "8a3319df725d7a9d7d374f78886258f4590a776d2112bc0c8b7ecf99e5bba655"
    "71f4bb44c20b64d594bf3228d6b69c47f7313858abb190ee773a49246b6a03fa"
    "b9ef337eb768c286570135a41fcbae60643e503a8126e3f053a9b70cf168fd66"
    "f7b008e07801d867e8823f28524980230d45b3d95556655aaea69d698fa18997"
    "09a47ecc80fe31e41f1301c791116513b66e68ff8430bfc416268fd9360d7469"
    "225febe20d8512b085fc47f7073f5eb47a1c3fecd2cda70806330a3dbc25c5cf"
    "e3e8afb54874c5892b2c4975cbce97d7a147be1590a3b8b4bdef2ae995650c01"
    "ace928c3e5c88af0d6483cc0531c29280c9ee193bb06942cc6bfbfafb9aee94c"
    "3536ef5f42923973e17a94b4bc400978ed75200b6885ccbd745635671d8ff589"
    "b576a08998581d25b4cf186267dfc8140f3443933b59b7a6a9eb45a32b724f9a"
    "aa4060c97ca576a1b32e5561c4f99813a34c7de5d722cabacd3b4a2ad1a2db0b"
    "98f413b27573cefdcc0cbbb95262a7986e390b9b52c77b6c61d50ca1d1b648bb"
    "ca633080c131842fef656a8b3c8e7f313a6f8096e182f4327e48c087b00d8c2d"
    "1d996d8c30fdf834eba2c657b982f29410b3a47aa03e9a06fda04ac729a26f3c"
    "db61f65e38986fa590ac3213c2d3d0725c8b3e3ff960f31cf37d50d211d2e013"
    "5a49913dfbf00703badefd46e5ba11066f579776408df39a51f69940f93827d1"
    "b8ecb90151b41ced8fb625676253d799250e2562bf5764caab9f66dd8b41fe4c"
    "9f2eadfce3874baf7b4a971b8cd5f1787107e5e3f0b2329e00236c4192b340a3"
    "3ff727d4cd7b92577839a785ad1138326357f2625b62968fed6d0a8dc59e81f6"
    "4ac9ff8772710a04176957918ff62896404f0762a9f9cc55fb32b9e1e648a2af"
    "634538bc1830b1f1f99007e9703b243e6a4d1a37ed122470e2bdf992f41bc4aa"
    "3c22b6ef2759be0d3c11691b417eb2be20911417d114dda148c03471bba19993"
    "a62a86bcb5b90cefaa2d1918a0b11576737eabe9639d4adf9c26df7e5b167e63"
    "e205a56d7e486afcbba3b9a57010a51958cd3dde8e53d76b699ca5924f8c52ed"
    "44deaa5c8b79a65d0dbf1aa69e24c1caa3c67d7c6702000a54fae020182936be"
    "9c14f2ee1aa4c2f725065d54e7ff614f3848a02538693dca2d009a117125b5fb"
    "f4a158a28724d60297e761cee8c490a11eeb99b897014068e793d5546603d1f6"
    "238012fb80deaa092d787176b1d1f88ec9efe08103063cf8abb82e96a31efd78"
    "9ed813e75417399d1761ec44b5b88385fb28ad36a3a5e6143c4f2a820ffe1594"
)
QROM_TABLE = list(bytes.fromhex(QROM_HEX))


def qrom(n: int) -> Spec:
    x = Register("x", list(range(n)))
    out = Register("out", list(range(n, n + LOOKUP_WIDTH)))

    def expect(v):
        import numpy as np

        return {"x": v["x"], "out": np.array(QROM_TABLE[: 1 << n], dtype=np.int64)[v["x"]]}

    return Spec(inputs=[x], outputs=[x, out], expect=expect)


qrom.__doc__ = ("""x: qubits 0..n-1 (the address, bit i is qubit i), out: the next 8 qubits (start at zero).
    Afterwards x is unchanged and out holds D[x], where D is the byte string below (D[x] is byte x, out bit k
    is bit k of that byte). The data is random: it has no formula. Hex, 1,024 bytes:
    """ + QROM_HEX)


TASKS = {"adder": adder, "comparator": comparator, "popcount": popcount,
         "multiplier": multiplier, "square": square, "lookup": lookup, "majority": majority,
         "qrom": qrom}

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
    "qrom": ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [], [6, 10]),
    "majority": ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [24, 32], [8, 32]),
}
V2_TASKS = ["multiplier", "square", "lookup", "majority", "qrom"]

DESCRIPTIONS = {name: fn.__doc__ for name, fn in TASKS.items()}
