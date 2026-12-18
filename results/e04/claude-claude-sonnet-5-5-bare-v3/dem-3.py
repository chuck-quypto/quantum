import math
import numpy as np


def solve():
    N = 1_000_000
    pa, pb, pc, pd = 0.01, 0.02, 0.005, 0.003

    def w(bit, p):
        return p if bit else 1.0 - p

    # State = c of the previous block (the error that flips the next block's D0).
    # Block constraints: a ^ b = prev, b ^ c ^ d = 0 (L0 is irrelevant here).
    M = np.zeros((2, 2))
    for prev in (0, 1):
        for c in (0, 1):
            for b in (0, 1):
                a = prev ^ b
                d = b ^ c
                M[prev, c] += w(a, pa) * w(b, pb) * w(c, pc) * w(d, pd)

    # Compute (M^N)[0][0] in log space with scaling.
    R = np.eye(2)
    rlog = 0.0
    B = M.copy()
    blog = 0.0
    n = N
    while n:
        if n & 1:
            R = R @ B
            rlog += blog
            s = R.max()
            R /= s
            rlog += math.log(s)
        n >>= 1
        if n:
            B = B @ B
            blog *= 2
            s = B.max()
            B /= s
            blog += math.log(s)

    return float(rlog + math.log(R[0, 0]))
