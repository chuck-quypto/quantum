"""Baseline: count the ones (repeated controlled increment), compare the count with floor(n/2) + 1 by
computing the carry out of count + (2^w - k) with temporary ANDs, copy that carry to the flag, then
uncompute the comparison and the count. About 2 n (w - 1) + 2 w Toffolis, w = ceil(log2(n + 1))."""
from qwb.referees.reversible import ReversibleCircuit


def THRESHOLD(n):
    return n // 2 + 1


import math



def popcount_ops(c, x, r, t):
    """Add the number of ones in x into the zero register r (repeated controlled increment)."""
    w = len(r)
    for ctrl in x:
        prev = ctrl
        for j in range(w - 1):
            c.and_compute(prev, r[j], t[j]); prev = t[j]
        for j in range(w - 1, 0, -1):
            c.cx(t[j - 1], r[j])
            c.and_uncompute(t[j - 2] if j >= 2 else ctrl, r[j - 1], t[j - 1])
        c.cx(ctrl, r[0])


def inverse(ops):
    swap = {"and": "unand", "unand": "and"}
    return [(swap.get(op[0], op[0]), *op[1:]) for op in reversed(ops)]


def at_least(c, r, k, g, flag):
    """flag ^= (r >= k) for a constant 1 <= k < 2^len(r): the carry out of r + (2^w - k)."""
    w = len(r)
    const = (1 << w) - k
    start = len(c.ops)
    carry = None  # None means the carry is the constant 0
    for i in range(w):
        if not (const >> i) & 1:
            if carry is not None:
                c.and_compute(r[i], carry, g[i]); carry = g[i]
        elif carry is None:
            carry = r[i]
        else:  # carry OR r[i] = NOT(NOT r[i] AND NOT carry)
            c.x(r[i]); c.x(carry)
            c.and_compute(r[i], carry, g[i])
            c.x(g[i]); c.x(r[i]); c.x(carry)
            carry = g[i]
    body = c.ops[start:]
    c.cx(carry, flag)
    c.ops.extend(inverse(body))


def build(n: int) -> ReversibleCircuit:
    w = max(1, math.ceil(math.log2(n + 1)))
    c = ReversibleCircuit(n + 1 + w + (w - 1) + w)
    x = list(range(n)); flag = n
    r = list(range(n + 1, n + 1 + w)); t = list(range(n + 1 + w, n + 2 * w)); g = list(range(n + 2 * w, n + 3 * w))
    start = len(c.ops)
    popcount_ops(c, x, r, t)
    count_ops = c.ops[start:]
    at_least(c, r, THRESHOLD(n), g, flag)
    c.ops.extend(inverse(count_ops))
    return c
