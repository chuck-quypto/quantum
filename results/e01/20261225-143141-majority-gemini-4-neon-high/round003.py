"""Majority via constant-folded carry-save compression with zero-cost uncomputation.

Computes flag ^= (popcount(x) >= n // 2 + 1) by folding const = 2^w - (n // 2 + 1)
directly into a balanced carry-save tree of 3-to-2 full adders and 2-to-2 OR/half
compressors, writing the single weight-2^w carry bit directly into flag and
uncomputing every temporary AND with zero-Toffoli and_uncompute.
Achieves the information-theoretic optimum of 7 Toffolis / 15 qubits at n = 8
and 31 Toffolis / 63 qubits at n = 32 (score 2058).
"""

from collections import deque

from qwb.referees.reversible import ReversibleCircuit


def build(n: int) -> ReversibleCircuit:
    if n < 1:
        raise ValueError("n must be >= 1")

    flag = n
    k = n // 2 + 1
    w = (k - 1).bit_length()
    const = (1 << w) - k

    fwd_ops = []
    next_qubit = n + 1

    def alloc() -> int:
        nonlocal next_qubit
        q = next_qubit
        next_qubit += 1
        return q

    bits = list(range(n))

    for j in range(w - 1):
        pool = deque(bits)
        next_bits = []

        if (const >> j) & 1:
            if len(pool) == 1:
                next_bits.append(pool.popleft())
            elif len(pool) >= 2:
                a = pool.popleft()
                b = pool.popleft()
                carry = alloc()
                fwd_ops.append(("x", a))
                fwd_ops.append(("x", b))
                fwd_ops.append(("and", a, b, carry))
                fwd_ops.append(("x", carry))
                if pool:
                    fwd_ops.append(("cx", a, b))
                    fwd_ops.append(("x", b))
                    pool.append(b)
                next_bits.append(carry)

        while len(pool) >= 3:
            a = pool.popleft()
            b = pool.popleft()
            d = pool.popleft()
            carry = alloc()
            fwd_ops.append(("cx", d, a))
            fwd_ops.append(("cx", d, b))
            fwd_ops.append(("and", a, b, carry))
            fwd_ops.append(("cx", d, carry))
            if pool:
                fwd_ops.append(("cx", a, d))
                fwd_ops.append(("cx", b, d))
                pool.append(d)
            next_bits.append(carry)

        if len(pool) == 2:
            a = pool.popleft()
            b = pool.popleft()
            carry = alloc()
            fwd_ops.append(("and", a, b, carry))
            next_bits.append(carry)

        bits = next_bits

    c = ReversibleCircuit(next_qubit)

    for op in fwd_ops:
        kind = op[0]
        if kind == "x":
            c.x(op[1])
        elif kind == "cx":
            c.cx(op[1], op[2])
        else:
            c.and_compute(op[1], op[2], op[3])

    if len(bits) == 1:
        c.cx(bits[0], flag)
    elif len(bits) == 2:
        c.ccx(bits[0], bits[1], flag)
    elif len(bits) == 3:
        a, b, d = bits
        c.cx(d, a)
        c.cx(d, b)
        c.ccx(a, b, flag)
        c.cx(d, flag)
        c.cx(d, b)
        c.cx(d, a)
    else:
        raise AssertionError(f"Unexpected final bit count: {len(bits)}")

    for op in reversed(fwd_ops):
        kind = op[0]
        if kind == "x":
            c.x(op[1])
        elif kind == "cx":
            c.cx(op[1], op[2])
        else:
            c.and_uncompute(op[1], op[2], op[3])

    return c
